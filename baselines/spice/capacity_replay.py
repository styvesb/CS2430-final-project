"""SPICE-style replay at many GPU expert-cache capacities, on the same footing as baselines/policy/replay.py. CPU only.

Same validation passes (evaluation_rows, all 75 requests), flat pool, scheduler and cost model
(simulate.COST_MODEL_MS, 64-slot coefficients: 0.709 ms/mandatory load, 0.629 ms/speculative load) as
`python -m baselines.policy.replay --suite final`, so 'model_ms_vs_demand' is the identical ratio.
Per capacity S (memory budget) the variants are:

  demand@lru               no prediction, LRU (the reference; matches sweep_replay_validation_v1)
  spice                    native SPICE-style policy (layer-ahead, l_min/tau/update from the CLI), S slots
  spice+enu                the same predictions with expected-next-use eviction, S slots
  spice-eqmem / +enu       the same with S - --surrogate-slots slots (SPICE's surrogate weights are charged to
                           the budget); the ratio is still against demand@lru at S slots

  .venv/bin/python -m baselines.spice.capacity_replay --spice-predictions P.npz --output experiments/X \
      --capacities 61,123,246,492,983,1984,2976 --workers 6 --pid-file experiments/X/replay_pids.txt
"""
import argparse
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from dataset_utils import load_dataset, split_masks

from .evaluate import DATASET, evaluation_rows, load_spice_predictions, sha256, write_csv, write_json
from .predictors import LayerPrior
from .simulate import simulate

_S = {}
VARIANTS = {'demand': dict(), 'spice': dict(layer=True), 'spice+enu': dict(layer=True, enu=True),
            'spice-eqmem': dict(layer=True, eq=True), 'spice-eqmem+enu': dict(layer=True, eq=True, enu=True)}


def _job(variant, capacity):
    import torch
    torch.set_num_threads(1)
    s, spec = _S, VARIANTS[variant]
    slots = capacity - (s['surrogate_slots'] if spec.get('eq') else 0)
    start = time.perf_counter()
    r = simulate(s['routing'], s['segments'], capacity=slots, per_segment=True,
                 pass_scores=s['prior'] if spec.get('layer') else None,
                 layer_ahead=s['spice'] if spec.get('layer') else None,
                 lookahead=4, predicted_per_layer=8, l_min=s['l_min'], tau=s['tau'], update=s['update'],
                 eviction_rule='enu' if spec.get('enu') else None)
    r.update(policy=variant, budget_capacity=capacity, slots=slots, seconds=time.perf_counter() - start)
    return r


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=Path, default=Path(DATASET))
    p.add_argument('--spice-predictions', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--split', choices=['validation', 'test'], default='validation')
    p.add_argument('--capacities', default='61,123,246,492,983,1984,2976')
    p.add_argument('--variants', default=','.join(VARIANTS))
    p.add_argument('--l-min', type=int, default=1, help='1 = the best SPICE setting (spice_3_comparison.md)')
    p.add_argument('--tau', type=float, default=0.7)
    p.add_argument('--update', choices=['replace', 'union'], default='replace')
    p.add_argument('--surrogate-slots', type=int, default=43, help='~406 MB BF16 surrogates = 43 expert slots')
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--pid-file', type=Path, default=None, help='worker PIDs, one per line')
    p.add_argument('--limit-requests', type=int, default=0)
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f'Refusing to overwrite {args.output}')
    variants = [v for v in args.variants.split(',') if v]
    if 'demand' not in variants or set(variants) - set(VARIANTS):
        p.error(f'--variants must include demand and be a subset of {list(VARIANTS)}')
    data = load_dataset(args.dataset)
    train, evaluation = split_masks(data, args.split)
    rows, segments = evaluation_rows(data, evaluation, args.limit_requests)
    routing = data['routing'][rows]
    prior = LayerPrior().fit(data['routing'][train])
    draft, report = load_spice_predictions(args.spice_predictions, rows, args.split)
    _S.update(routing=routing, segments=segments, prior=prior.pass_scores(len(rows)), spice=draft,
              l_min=args.l_min, tau=args.tau, update=args.update, surrogate_slots=args.surrogate_slots)
    caps = [int(x) for x in args.capacities.split(',')]
    jobs = sorted(((v, c) for c in caps for v in variants), key=lambda j: -j[1])   # slowest first
    out = []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('fork')) as pool:
        futures = [pool.submit(_job, *j) for j in jobs]
        if args.pid_file:
            args.pid_file.parent.mkdir(parents=True, exist_ok=True)
            args.pid_file.write_text(''.join(f'{pid}\n' for pid in sorted(pool._processes)))
        for f in futures:
            r = f.result(); out.append(r)
            print(f"S={r['budget_capacity']} {r['policy']} ({r['slots']} slots): loads/pass {r['loads_per_pass']:.1f} "
                  f"spec/pass {r['speculative_loads'] / r['passes']:.1f} {r['seconds']:.0f}s", flush=True)
    for r in out:
        d = next(x for x in out if x['policy'] == 'demand' and x['budget_capacity'] == r['budget_capacity'])
        r['model_ms_vs_demand'] = r['model_ms'] / d['model_ms']
        r['prefetches_per_pass'] = r['speculative_loads'] / r['passes']
        if r['speculative_loads']:
            r['misses_avoided_per_prefetch'] = (d['misses'] - r['misses']) / r['speculative_loads']
        r.pop('cost_model')
    args.output.mkdir(parents=True)
    write_json(args.output / 'residency.json', out); write_csv(args.output / 'residency.csv', out)
    write_json(args.output / 'config.json', dict({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               dataset_sha256=sha256(args.dataset), passes=len(rows), requests=len(segments),
               spice_predictions=report, note='time = fitted midterm cost model (64-slot coefficients), not measured'))
    print('Wrote', args.output)


if __name__ == '__main__':
    main()
