"""Precompute SPICE layer-ahead predictions for one split, plus the predictor's own latency.

  python -m baselines.spice.predict --states experiments/spice_states_v1 \\
      --model-dir models/qwen3-target --checkpoint experiments/spice_draft_v1/best.pt \\
      --split validation --output experiments/spice_predictions_validation_v1.npz

For every pass of the split and every anchor layer a (0..L-2), SPICE rolls out
from the target's true state entering layer a and scores layers a+1..a+d,
d = min(l_max, L-1-a). Saved (consumed by `evaluate.py --spice-predictions`):
  rows        (n,)               dataset row of each pass
  scores      (n, L-1, l_max, E) float16 pass scores (sum of the 3 tokens' probs); 0 past the last layer
  confidence  (n, L-1, l_max)    mean top-k probability mass; NaN past the last layer
The latency benchmark times one live-style rollout (one pass, 3 tokens) per
depth on the device, which a live system would pay on the GPU at every layer.
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from . import model as spice
from .train import split_requests


def benchmark(model, store, request, device, dtype, l_max, repeats=50):
    """Median ms for one pass's rollout from a middle anchor at each depth 1..l_max."""
    idx = store.request_passes(request)[:1]
    L = store.config.num_hidden_layers
    result = {}
    with torch.no_grad():
        for depth in range(1, l_max + 1):
            anchor = min(L // 2, L - 1 - depth)    # a middle layer with room for the full depth
            batch = spice.Batch(store, request, idx, anchor, depth + 1, device, dtype)
            times = []
            for i in range(repeats + 5):
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                model.rollout(batch)
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                if i >= 5:
                    times.append((time.perf_counter() - t0) * 1e3)
            result[depth] = float(np.median(times))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--states', type=Path, required=True)
    p.add_argument('--model-dir', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--split', choices=['validation', 'test'], default='validation')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--dataset', type=Path, default=None)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--dtype', default='bfloat16', choices=['bfloat16', 'float32'])
    p.add_argument('--max-batch', type=int, default=128)
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f'Refusing to overwrite {args.output}')

    store = spice.StateStore(args.states)
    dataset = args.dataset or Path(store.plan['dataset'])
    requests = split_requests(store, dataset).get(args.split, [])
    if not requests:
        raise SystemExit(f'No {args.split} requests in the collection')
    device, dtype = torch.device(args.device), getattr(torch, args.dtype)
    model, checkpoint = spice.load(args.checkpoint, args.model_dir, device, dtype)
    l_max = int(checkpoint['l_max'])
    L, E = store.config.num_hidden_layers, store.config.num_experts
    passes = np.concatenate([store.request_passes(r) for r in requests])
    position = {int(i): n for n, i in enumerate(passes)}
    scores = np.zeros((len(passes), L - 1, l_max, E), np.float16)
    confidence = np.full((len(passes), L - 1, l_max), np.nan, np.float32)
    started = time.time()
    with torch.no_grad():
        for r in requests:
            idx_all = store.request_passes(r)
            for s in range(0, len(idx_all), args.max_batch):
                idx = idx_all[s:s + args.max_batch]
                rows = [position[int(i)] for i in idx]
                for anchor in range(L - 1):
                    depth = min(l_max, L - 1 - anchor)
                    out = model.rollout(spice.Batch(store, r, idx, anchor, depth + 1, device, dtype))
                    for d in range(1, depth + 1):
                        probs, conf, _ = out[d]
                        scores[rows, anchor, d - 1] = spice.pass_scores(probs).float().cpu().numpy()
                        confidence[rows, anchor, d - 1] = conf.mean(1).float().cpu().numpy()
    latency = benchmark(model, store, requests[0], device, dtype, l_max)
    report = dict(split=args.split, passes=len(passes), requests=len(requests), l_max=l_max,
                  checkpoint=str(args.checkpoint), checkpoint_step=int(checkpoint['step']),
                  states_fingerprint=store.plan['fingerprint'], device=str(device), dtype=args.dtype,
                  rollout_ms_by_depth=latency, seconds=time.time() - started,
                  note='rollout_ms is one pass (3 tokens) on this device; a live system pays it per layer')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + '.tmp.npz')
    np.savez(temporary, rows=store.rows[passes], scores=scores, confidence=confidence,
             report_json=np.asarray(json.dumps(report)))
    os.replace(temporary, args.output)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
