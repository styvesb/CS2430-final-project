"""Residency replay for budget / threshold / history-blend variants (CPU; modeled time, not measured).

Same scheduler, lookahead (4), cost model and rows as baselines.spice.evaluate. Policies are
(name, scores, K, min_score); K = predicted experts per layer, min_score drops weaker selections.

  .venv/bin/python -m baselines.history.replay --output experiments/history_replay_validation_v1
"""
import argparse
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from baselines.spice.evaluate import (CHECKPOINTS, DATASET, draft_scores, evaluation_rows, sha256,
                                      write_csv, write_json)
from baselines.spice.simulate import simulate
from dataset_utils import load_dataset, split_masks

from .predictors import blend, ema_union

_SHARED = {}


def _job(label, capacity):
    import torch
    torch.set_num_threads(1)
    s = _SHARED; spec = s['specs'][label]
    start = time.perf_counter()
    r = simulate(s['routing'], s['segments'], capacity=capacity, pass_scores=spec['scores'],
                 lookahead=4, predicted_per_layer=spec['k'], prefetch_min_score=spec['min_score'])
    return dict(policy=label, k=spec['k'], min_score=spec['min_score'], seconds=time.perf_counter() - start, **r)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=Path, default=Path(DATASET))
    p.add_argument('--split', choices=['validation', 'test'], default='validation')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--capacities', default='64,256')
    p.add_argument('--beta', type=float, default=0.7); p.add_argument('--w', type=float, default=0.25)
    p.add_argument('--budgets', default='2,4,6,8'); p.add_argument('--thresholds', default='0.7,0.8,0.9')
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f'Refusing to overwrite {args.output}')
    data = load_dataset(args.dataset)
    train, evaluation = split_masks(data, args.split)
    rows, segments = evaluation_rows(data, evaluation, 0)
    routing, labels = data['routing'][rows], data['Y'][rows]
    draft = draft_scores(CHECKPOINTS['ridge'], data['X'][rows])
    mixed = blend(draft, ema_union(labels, segments, args.beta), args.w)
    specs = {'demand': dict(scores=None, k=8, min_score=None)}
    for k in [int(x) for x in args.budgets.split(',')]:
        specs[f'ridge K={k}'] = dict(scores=draft, k=k, min_score=None)
        specs[f'ridge+history K={k}'] = dict(scores=mixed, k=k, min_score=None)
    for t in [float(x) for x in args.thresholds.split(',')]:
        specs[f'ridge K=8 tau={t}'] = dict(scores=draft, k=8, min_score=t)
        specs[f'ridge+history K=8 tau={t}'] = dict(scores=mixed, k=8, min_score=t)
    _SHARED.update(routing=routing, segments=segments, specs=specs)
    caps = [int(x) for x in args.capacities.split(',')]
    jobs = [(l, c) for c in caps for l in specs]
    out = []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('fork')) as pool:
        for f in [pool.submit(_job, *j) for j in jobs]:
            r = f.result(); out.append(r)
            print(f"S={r['capacity']} {r['policy']}: loads/pass {r['loads_per_pass']:.1f} {r['seconds']:.0f}s", flush=True)
    for r in out:
        d = next(x for x in out if x['policy'] == 'demand' and x['capacity'] == r['capacity'])
        r['model_ms_vs_demand'] = r['model_ms'] / d['model_ms']
        r['prefetches_per_pass'] = r['speculative_loads'] / r['passes']
        if r['speculative_loads']:
            r['misses_avoided_per_prefetch'] = (d['misses'] - r['misses']) / r['speculative_loads']
        c = r.pop('cost_model')
        r.update(breakeven_misses_per_prefetch=c['ms_per_speculative_load'] / c['ms_per_mandatory_load'],
                 cost_coefficients=c['coefficients'])
    args.output.mkdir(parents=True)
    write_json(args.output / 'residency.json', out); write_csv(args.output / 'residency.csv', out)
    write_json(args.output / 'config.json', dict({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                                                 dataset_sha256=sha256(args.dataset), passes=len(rows)))
    print('Wrote', args.output)


if __name__ == '__main__':
    main()
