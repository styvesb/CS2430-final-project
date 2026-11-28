"""Phase 1: target hidden states, router logits and context KV for SPICE (GPU recommended).

Teacher-forced and exact: every verification pass is rebuilt from the exported
token IDs (spice_tokens_v*.npz) and run through the target, so the states are
those the target computed for that pass, including rejected draft tokens.

Layer-major: all selected requests advance one layer at a time and only that
layer's weights (~1.3 GB for Qwen3-30B-A3B) are on the device, so any single
GPU with >= ~8 GB works and the 61 GB checkpoint is read from disk once. Each
request is one packed sequence: its accepted context (positions 0..p_max-1)
followed by one 3-token block per pass; a block attends to the context before
its own position plus itself (causal), exactly what the target saw.

  python -m baselines.spice.collect_states --model-dir models/qwen3-target \\
      --dataset experiments/vpr_merged_20261106_v1/eagle3_expert_demand_v3.npz \\
      --tokens experiments/spice_tokens_v1.npz --output experiments/spice_states_v1 --plan-only

Selection: all validation and test requests plus --train-requests training
requests sampled with --seed (by request). Outputs (bf16 stored as uint16 bits):
  layout.npz              rows, passes, requests, offsets (see write_layout)
  states/layer_XX.npy     (passes, 3, hidden) state entering layer XX, XX = 0..L
  router/layer_XX.npy     (passes, 3, experts) float32 router logits
  kv/layer_XX.npy         (context tokens, 2, kv_heads, head_dim) post-RoPE K and V
  routing_check.json      recomputed top-k vs the recorded vLLM routing, per layer
Resumable after every layer; refuses to touch an output made from other inputs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from . import qwen3


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(2 ** 20), b''):
            h.update(block)
    return h.hexdigest()


def to_bits(tensor):
    return tensor.detach().to('cpu', torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16)


def from_bits(array):
    return torch.from_numpy(np.array(array, dtype=np.uint16).view(np.int16)).view(torch.bfloat16)


def write_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temporary, path)


def select_requests(tokens, splits_of_rows, train_requests, seed, limit=0):
    """Indices into tokens['request_attempt_ids']: all validation/test plus sampled train."""
    first_row = {}
    for row, request in zip(tokens['rows'], tokens['request_index']):
        first_row.setdefault(int(request), int(row))
    split = {r: str(splits_of_rows[row]) for r, row in first_row.items()}
    chosen = []
    for name in ('validation', 'test'):
        ids = sorted(r for r, s in split.items() if s == name)
        chosen += ids[:limit] if limit else ids
    train = sorted(r for r, s in split.items() if s == 'train')
    rng = np.random.default_rng(seed)
    count = min(train_requests or len(train), len(train), limit or len(train))
    chosen += sorted(rng.choice(train, size=count, replace=False).tolist()) if count else []
    return sorted(chosen), split


def build_layout(tokens, requests):
    """Packed sequences: per request, context tokens then one 3-token block per pass."""
    per_request = {r: [] for r in requests}
    for i, r in enumerate(tokens['request_index'].tolist()):
        if r in per_request:
            per_request[r].append(i)
    offsets = tokens['sequence_offsets']
    pass_entries, packed_ids, packed_pos = [], [], []
    request_rows = []
    context_start, packed_start = 0, 0
    for r in requests:
        entries = sorted(per_request[r], key=lambda i: int(tokens['pass_positions'][i]))
        if not entries:
            continue
        positions = tokens['pass_positions'][entries]
        p_max = int(positions.max())
        sequence = tokens['sequence_tokens'][offsets[r]:offsets[r + 1]]
        if len(sequence) < p_max:
            raise ValueError(f'Context shorter than pass position for request {r}')
        ids = list(sequence[:p_max]) + [int(t) for i in entries for t in tokens['pass_tokens'][i]]
        pos = list(range(p_max)) + [int(p) + j for p in positions for j in range(3)]
        request_rows.append((r, packed_start, len(ids), context_start, p_max, len(pass_entries), len(entries)))
        for k, i in enumerate(entries):
            pass_entries.append((i, len(request_rows) - 1, p_max + 3 * k, int(tokens['pass_positions'][i])))
        packed_ids += ids
        packed_pos += pos
        packed_start += len(ids)
        context_start += p_max
    return dict(
        requests=np.asarray(request_rows, np.int64).reshape(-1, 7),   # see REQUEST_FIELDS
        passes=np.asarray(pass_entries, np.int64).reshape(-1, 4),     # token entry, request, block start, position
        rows=tokens['rows'][[e[0] for e in pass_entries]].astype(np.int64),
        packed_ids=np.asarray(packed_ids, np.int64), packed_positions=np.asarray(packed_pos, np.int64),
        context_tokens=np.int64(context_start))


REQUEST_FIELDS = ('token_request', 'packed_start', 'packed_length', 'context_start', 'context_length',
                  'first_pass', 'pass_count')


def request_mask(context_length, blocks, device):
    """Bool (L, L): causal over the context; block b sees context[:p_b] and itself causally."""
    length = context_length + 3 * len(blocks)
    mask = torch.zeros(length, length, dtype=torch.bool, device=device)
    mask[:context_length, :context_length] = torch.ones(context_length, context_length, dtype=torch.bool,
                                                        device=device).tril()
    causal3 = torch.ones(3, 3, dtype=torch.bool, device=device).tril()
    for b, position in enumerate(blocks):
        s = context_length + 3 * b
        mask[s:s + 3, :position] = True
        mask[s:s + 3, s:s + 3] = causal3
    return mask


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model-dir', type=Path, required=True)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--tokens', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--train-requests', type=int, default=400, help='0 = all training requests')
    p.add_argument('--seed', type=int, default=2430)
    p.add_argument('--limit-requests', type=int, default=0, help='Quick check: at most N requests per split')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--dtype', default='bfloat16', choices=['bfloat16', 'float32'])
    p.add_argument('--moe-chunk', type=int, default=32768, help='Tokens per expert-dispatch chunk')
    p.add_argument('--plan-only', action='store_true', help='Print the selection and sizes, then exit')
    return p.parse_args(argv)


def plan(args):
    tokens = dict(np.load(args.tokens, allow_pickle=False))
    report = json.loads(str(tokens.pop('report_json')))
    with np.load(args.dataset, allow_pickle=False) as data:
        splits, routing = data['splits'], data['routing']
    config = qwen3.Qwen3Config.load(args.model_dir)
    if routing.shape[1:] != (3, config.num_hidden_layers, config.num_experts_per_tok):
        raise ValueError('Dataset routing does not match the model config')
    requests, split = select_requests(tokens, splits, args.train_requests, args.seed, args.limit_requests)
    layout = build_layout(tokens, requests)
    n, t = len(layout['passes']), int(layout['context_tokens'])
    layers, h = config.num_hidden_layers, config.hidden_size
    kv_bytes = t * layers * 2 * config.num_key_value_heads * config.head_dim * 2
    state_bytes = n * 3 * (layers + 1) * h * 2
    router_bytes = n * 3 * layers * config.num_experts * 4
    summary = dict(
        dataset_sha256=report['dataset_sha256'], tokens_sha256=sha256(args.tokens),
        model_config=config.__dict__, selected_requests=len(layout['requests']),
        requests_by_split={s: int(sum(split[int(r)] == s for r in layout['requests'][:, 0]))
                           for s in ('train', 'validation', 'test')},
        passes=n, context_tokens=t, packed_tokens=len(layout['packed_ids']),
        output_gib=round((kv_bytes + state_bytes + router_bytes) / 2 ** 30, 1),
        device_memory_gib_approx=round((len(layout['packed_ids']) * h * 2 * 3 + 1.5e9) / 2 ** 30, 1),
        train_requests=args.train_requests, seed=args.seed, limit_requests=args.limit_requests, dtype=args.dtype)
    return tokens, report, splits, routing, config, layout, summary


def main(argv=None):
    args = parse_args(argv)
    tokens, report, splits, routing, config, layout, summary = plan(args)
    if report['dataset_sha256'] != sha256(args.dataset):
        raise SystemExit('Token export was made from a different dataset file')
    print(json.dumps(summary, indent=2), flush=True)
    if args.plan_only:
        return
    out = args.output
    progress_path = out / 'progress.json'
    fingerprint = hashlib.sha256(json.dumps(summary, sort_keys=True).encode()).hexdigest()
    if out.exists():
        if not progress_path.exists() or json.loads(progress_path.read_text())['fingerprint'] != fingerprint:
            raise SystemExit(f'Refusing to reuse {out}: it is not a resumable run with identical inputs')
        if (out / 'complete.json').exists():
            raise SystemExit(f'{out} is already complete')
        start_layer = json.loads(progress_path.read_text())['next_layer']
        print(f'Resuming at layer {start_layer}', flush=True)
    else:
        for sub in ('states', 'router', 'kv', 'checkpoint'):
            (out / sub).mkdir(parents=True)
        np.savez(out / 'layout.npz', **{k: v for k, v in layout.items()},
                 request_fields=np.asarray(REQUEST_FIELDS))
        write_json(out / 'plan.json', dict(summary, fingerprint=fingerprint, model_dir=str(args.model_dir),
                                           dataset=str(args.dataset), tokens=str(args.tokens)))
        start_layer = 0
        write_json(progress_path, dict(fingerprint=fingerprint, next_layer=0))

    device, dtype = torch.device(args.device), getattr(torch, args.dtype)
    weights = qwen3.Weights(args.model_dir)
    packed_pos = torch.from_numpy(layout['packed_positions']).to(device)
    if start_layer == 0:
        embed = weights.get('model.embed_tokens.weight', device, dtype)
        hidden = embed[torch.from_numpy(layout['packed_ids']).to(device)]
        del embed
    else:
        saved = np.load(out / 'checkpoint' / 'hidden.npy')
        hidden = (torch.from_numpy(saved) if saved.dtype == np.float32 else from_bits(saved)).to(device, dtype)

    requests, passes = layout['requests'], layout['passes']
    block_index = torch.from_numpy(
        np.asarray([requests[r, 1] + b + j for _, r, b, _ in passes for j in range(3)], np.int64)).to(device)
    recorded = routing[layout['rows']]                                   # (n, 3, L, k)
    check = json.loads((out / 'routing_check.json').read_text()) if start_layer else dict(layers=[])
    check['layers'] = [c for c in check['layers'] if c['layer'] < start_layer]
    n, k = len(passes), config.num_experts_per_tok
    started = time.time()

    for layer in range(start_layer, config.num_hidden_layers + 1):
        states = np.lib.format.open_memmap(out / 'states' / f'layer_{layer:02d}.npy', mode='w+',
                                           dtype=np.uint16, shape=(n, 3, config.hidden_size))
        states[:] = to_bits(hidden[block_index]).reshape(n, 3, -1)
        states.flush()
        if layer == config.num_hidden_layers:
            break
        t0 = time.time()
        attention = qwen3.load_attention(weights, layer, device, dtype)
        experts = qwen3.load_experts(weights, layer, config, device, dtype)
        kv = np.lib.format.open_memmap(out / 'kv' / f'layer_{layer:02d}.npy', mode='w+', dtype=np.uint16,
                                       shape=(int(layout['context_tokens']), 2, config.num_key_value_heads,
                                              config.head_dim))
        z = torch.empty_like(hidden)
        for (_, start, length, c_start, c_len, first, count) in requests:
            blocks = [int(p) for p in passes[first:first + count, 3]]
            h = hidden[start:start + length]
            x = qwen3.rms_norm(h, attention.input_norm, config.rms_norm_eps)
            q, key, value = qwen3.project_qkv(x, attention, packed_pos[start:start + length], config)
            mask = request_mask(int(c_len), blocks, device)
            z[start:start + length] = h + qwen3.attend(q, key, value, mask, attention, config)
            kv[c_start:c_start + c_len] = to_bits(
                torch.stack([key[:, :c_len], value[:, :c_len]]).permute(2, 0, 1, 3))
        kv.flush()
        new_hidden = torch.empty_like(hidden)
        logits_all = torch.empty(len(hidden), config.num_experts, dtype=torch.float32, device=device)
        index_all = torch.empty(len(hidden), k, dtype=torch.long, device=device)
        for s in range(0, len(hidden), args.moe_chunk):
            zc = z[s:s + args.moe_chunk]
            x = qwen3.rms_norm(zc, attention.post_norm, config.rms_norm_eps)
            logits, top, index = qwen3.route(x, attention.router, config)
            new_hidden[s:s + args.moe_chunk] = zc + qwen3.experts_forward(x, top, index, experts)
            logits_all[s:s + args.moe_chunk], index_all[s:s + args.moe_chunk] = logits.float(), index
        router = np.lib.format.open_memmap(out / 'router' / f'layer_{layer:02d}.npy', mode='w+',
                                           dtype=np.float32, shape=(n, 3, config.num_experts))
        router[:] = logits_all[block_index].cpu().numpy().reshape(n, 3, -1)
        router.flush()
        ours = np.sort(index_all[block_index].cpu().numpy().reshape(n, 3, k), axis=-1)
        theirs = np.sort(recorded[:, :, layer, :].astype(np.int64), axis=-1)
        overlap = (ours[..., :, None] == theirs[..., None, :]).any(-1).mean(-1)
        check['layers'].append(dict(layer=layer, exact_set_fraction=float((overlap == 1).mean()),
                                    mean_overlap=float(overlap.mean())))
        hidden = new_hidden
        del z, new_hidden, logits_all, index_all, attention, experts
        np.save(out / 'checkpoint' / 'hidden.tmp.npy',
                hidden.float().cpu().numpy() if dtype == torch.float32 else to_bits(hidden))
        os.replace(out / 'checkpoint' / 'hidden.tmp.npy', out / 'checkpoint' / 'hidden.npy')
        write_json(out / 'routing_check.json', check)
        write_json(progress_path, dict(fingerprint=fingerprint, next_layer=layer + 1))
        print(f'layer {layer}: {time.time() - t0:.1f}s, routing exact-set {check["layers"][-1]["exact_set_fraction"]:.4f}'
              f', overlap {check["layers"][-1]["mean_overlap"]:.4f}', flush=True)

    rates = [c['exact_set_fraction'] for c in check['layers']]
    check['summary'] = dict(mean_exact_set_fraction=float(np.mean(rates)),
                            mean_overlap=float(np.mean([c['mean_overlap'] for c in check['layers']])))
    write_json(out / 'routing_check.json', check)
    (out / 'checkpoint' / 'hidden.npy').unlink(missing_ok=True)
    write_json(out / 'complete.json', dict(seconds_this_session=time.time() - started,
                                           routing_check=check['summary']))
    print(f'Done: {out}; routing agreement with vLLM {check["summary"]}', flush=True)


if __name__ == '__main__':
    main()
