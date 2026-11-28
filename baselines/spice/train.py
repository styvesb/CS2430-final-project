"""Train the SPICE draft (LoRE surrogates + routing history) on collected target states.

  python -m baselines.spice.train --states experiments/spice_states_v1 \\
      --model-dir models/qwen3-target --output experiments/spice_draft_v1

Training requests come from the train split only; the checkpoint with the best
validation Recall@8 (mean over horizons 1..l_max, fixed validation sample) is
kept, as model selection for our own heads was done on validation. Each step
samples one training request (weighted by passes), up to --batch-passes of its
passes and one anchor layer, and rolls out l_max + 1 layers, as SPICE trains
anchor-reinitialised lookahead. Resumable from the last saved step.
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from . import model as spice


def split_requests(store, dataset):
    with np.load(dataset, allow_pickle=False) as data:
        splits = data['splits']
    out = {}
    for r in range(len(store.requests)):
        idx = store.request_passes(r)
        out.setdefault(str(splits[store.rows[idx[0]]]), []).append(r)
    return out


def evaluate(model, store, requests, anchors, l_max, device, dtype, max_passes=64):
    """Recall@8 per horizon on a fixed sample: pass score = sum of the 3 tokens' predicted probs."""
    L = store.config.num_hidden_layers
    hits = {h: [] for h in range(1, l_max + 1)}
    kl = []
    with torch.no_grad():
        for r, anchor in zip(requests, anchors):
            idx = store.request_passes(r)[:max_passes]
            steps = min(l_max + 1, L - anchor)
            batch = spice.Batch(store, r, idx, anchor, steps, device, dtype)
            out = model.rollout(batch)
            for step, (probs, _, _) in enumerate(out):
                target = batch.target_probs[step]
                kl.append(torch.nn.functional.kl_div(probs.clamp_min(1e-8).log().flatten(0, 1),
                                                     target.flatten(0, 1), reduction='batchmean').item())
                if step == 0:
                    continue
                needed = torch.zeros_like(probs[:, 0])
                needed.scatter_(1, torch.topk(target, store.config.num_experts_per_tok, -1).indices.flatten(1), 1)
                hits[step].append(spice.recall_at(spice.pass_scores(probs), needed))
    recall = {h: float(np.mean(v)) for h, v in hits.items() if v}
    return dict(recall8=recall, mean_recall8=float(np.mean(list(recall.values()))), route_kl=float(np.mean(kl)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--states', type=Path, required=True)
    p.add_argument('--model-dir', type=Path, required=True)
    p.add_argument('--dataset', type=Path, default=None, help='Defaults to the one recorded in the states plan')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=20000)
    p.add_argument('--batch-passes', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--rank', type=int, default=16)
    p.add_argument('--context-dim', type=int, default=64)
    p.add_argument('--l-max', type=int, default=6)
    p.add_argument('--align-lambda', type=float, default=0.1)
    p.add_argument('--align', choices=['relative', 'raw'], default='relative')
    p.add_argument('--eval-every', type=int, default=1000)
    p.add_argument('--eval-requests', type=int, default=40)
    p.add_argument('--seed', type=int, default=2430)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--dtype', default='bfloat16', choices=['bfloat16', 'float32'])
    args = p.parse_args(argv)

    store = spice.StateStore(args.states)
    dataset = args.dataset or Path(store.plan['dataset'])
    splits = split_requests(store, dataset)
    train, validation = splits.get('train', []), splits.get('validation', [])
    if not train or not validation:
        raise SystemExit('Need training and validation requests in the collection')
    device, dtype = torch.device(args.device), getattr(torch, args.dtype)
    torch.manual_seed(args.seed)
    model = spice.SPICEDraft.from_model_dir(args.model_dir, device, dtype, rank=args.rank,
                                            context_dim=args.context_dim)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    L = store.config.num_hidden_layers

    out = args.output
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(dataset=str(dataset), train_requests=len(train), validation_requests=len(validation),
                  states_fingerprint=store.plan['fingerprint'])
    if out.exists():
        saved = json.loads((out / 'config.json').read_text())
        if {k: saved.get(k) for k in config if k != 'steps'} != {k: v for k, v in config.items() if k != 'steps'}:
            raise SystemExit(f'Refusing to resume {out} with different settings')
        last = torch.load(out / 'last.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(last['state'])
        optimizer.load_state_dict(last['optimizer'])
        start, best = last['step'], last['best']
        history = json.loads((out / 'history.json').read_text())
        rng_state = last['rng']
        print(f'Resuming at step {start}', flush=True)
    else:
        out.mkdir(parents=True)
        (out / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
        start, best, history, rng_state = 0, -1.0, [], None
    rng = np.random.default_rng(args.seed)
    if rng_state is not None:
        rng.bit_generator.state = json.loads(rng_state)
    eval_rng = np.random.default_rng(args.seed + 1)
    eval_requests = eval_rng.choice(validation, size=min(args.eval_requests, len(validation)), replace=False)
    eval_anchors = eval_rng.integers(0, L - 1, size=len(eval_requests))
    weights = np.array([store.requests[r, 6] for r in train], np.float64)
    weights /= weights.sum()

    started, running = time.time(), []
    for step in range(start, args.steps):
        model.train()
        r = int(rng.choice(train, p=weights))
        passes = store.request_passes(r)
        idx = rng.choice(passes, size=min(args.batch_passes, len(passes)), replace=False)
        anchor = int(rng.integers(0, L - 1))
        batch = spice.Batch(store, r, idx, anchor, min(args.l_max + 1, L - anchor), device, dtype)
        loss, route, align = spice.losses(model.rollout(batch), batch, args.align_lambda, args.align)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running.append((loss.item(), route.item(), align.item()))
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            model.eval()
            metrics = evaluate(model, store, eval_requests, eval_anchors, args.l_max, device, dtype)
            mean = np.mean(running, axis=0)
            record = dict(step=step + 1, train_loss=float(mean[0]), train_route_kl=float(mean[1]),
                          train_align=float(mean[2]), seconds=time.time() - started, **metrics)
            history.append(record)
            running = []
            if metrics['mean_recall8'] > best:
                best = metrics['mean_recall8']
                spice.save(model, out / 'best.pt', dict(step=step + 1, validation=metrics,
                                                        l_max=args.l_max, config=json.dumps(config)))
            temporary = out / 'last.tmp.pt'
            torch.save(dict(state=model.state_dict(), optimizer=optimizer.state_dict(), step=step + 1,
                            best=best, rng=json.dumps(rng.bit_generator.state)), temporary)
            os.replace(temporary, out / 'last.pt')
            (out / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
            print(f"step {step + 1}: loss {record['train_loss']:.4f} (KL {record['train_route_kl']:.4f}, "
                  f"align {record['train_align']:.4f}); val R@8 {metrics['mean_recall8']:.4f} "
                  f"{ {h: round(v, 3) for h, v in metrics['recall8'].items()} }", flush=True)
    (out / 'complete.json').write_text(json.dumps(dict(best_mean_recall8=best, steps=args.steps)) + '\n')


if __name__ == '__main__':
    main()
