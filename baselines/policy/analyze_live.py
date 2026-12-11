"""Paired analysis of a live capacity_experiment run (measured.jsonl): latency ratio to a reference mode.

Statistic (as the midterm report): geometric mean over prompts of [policy's per-prompt median latency /
reference's], 95% interval from 5,000 prompt bootstrap resamples. Also loads, prefetches and prompts won.

  python -m baselines.policy.analyze_live experiments/policy_live_v1/slots64 --ref demand@lru
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np


def load(folder):
    return [json.loads(l) for l in open(Path(folder) / 'measured.jsonl')]


def analyze(folder, ref, length=24, draws=5000, seed=0):
    rows = [r for r in load(folder) if r['max_tokens'] == length and r['kind'] == 'measured']
    modes = list(dict.fromkeys(r['mode'] for r in rows))
    prompts = sorted({r['prompt_id'] for r in rows})
    med = {m: np.array([statistics.median(r['timing']['request_latency_ms'] for r in rows
                                          if r['mode'] == m and r['prompt_id'] == p) for p in prompts]) for m in modes}
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(prompts), (draws, len(prompts)))
    ex = lambda r: r['diagnostics']['measurement']['execution']
    out = []
    for m in modes:
        ratio = med[m] / med[ref]
        boot = np.exp(np.log(ratio)[idx].mean(1))
        mine = [r for r in rows if r['mode'] == m]
        out.append(dict(mode=m, ratio=float(np.exp(np.log(ratio).mean())), lo=float(np.percentile(boot, 2.5)),
                        hi=float(np.percentile(boot, 97.5)), prompts_faster=int((ratio < 1).sum()), prompts=len(prompts),
                        mean_latency_ms=float(np.mean([r['timing']['request_latency_ms'] for r in mine])),
                        loads=float(np.mean([ex(r)['cache_loads'] for r in mine])),
                        prefetches=float(np.mean([ex(r)['scheduler']['speculative_loads'] for r in mine])),
                        hits=float(np.mean([ex(r)['cache_hits'] for r in mine])), n=len(mine)))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('folder'); p.add_argument('--ref', default='demand@lru')
    p.add_argument('--json', action='store_true')
    a = p.parse_args()
    res = analyze(a.folder, a.ref)
    if a.json:
        print(json.dumps(res, indent=1)); sys.exit()
    print(f"{'mode':26s} {'vs '+a.ref:>12s}  95% CI            faster   mean ms  loads  prefetch")
    for r in res:
        print(f"{r['mode']:26s} {r['ratio']:12.3f}  [{r['lo']:.3f}, {r['hi']:.3f}]  {r['prompts_faster']:2d}/{r['prompts']}  "
              f"{r['mean_latency_ms']:8.0f} {r['loads']:7.0f} {r['prefetches']:7.0f}")
