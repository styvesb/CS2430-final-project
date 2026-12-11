"""MoE-Infinity-style baseline vs. our heads: offline recall + trace-driven residency replay (CPU).

Nothing is tuned: the EAMC is every training request's final EAM, depth is the shared l_max=6
(the scheduler protects a 4-layer window), so --split test may be run once after validation.

  OPENBLAS_NUM_THREADS=2 .venv/bin/python -m baselines.moeinf.evaluate \
      --output experiments/moeinf_validation_v1 --capacities 8,64,256
"""
import argparse
import multiprocessing
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from baselines.spice.evaluate import (CHECKPOINTS, DATASET, draft_scores, evaluation_rows, metrics,
                                      sha256, write_csv, write_json)
from baselines.spice.predictors import (LayerPrior, occurrence_scores, oracle_scores,
                                        previous_pass_scores)
from baselines.spice.simulate import simulate
from dataset_utils import history_links, load_dataset, request_segments, split_masks

from .predictor import EAMC, MoEInfinity, history_before_pass, request_matrices

POLICIES = ('demand', 'previous_pass', 'ridge', 'oracle', 'moeinf', 'moeinf_layer')
_SHARED = {}


def _job(policy, capacity):
    import torch
    torch.set_num_threads(1)
    s = _SHARED
    start = time.perf_counter()
    result = simulate(s['routing'], s['segments'], capacity=capacity,
                      pass_scores=s['pass_scores'].get(policy),
                      layer_ahead=s['model'] if policy == 'moeinf_layer' else None,
                      lookahead=4, predicted_per_layer=8, l_min=1, tau=0.0)
    return dict(policy=policy, seconds=time.perf_counter() - start, **result)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=Path, default=Path(DATASET))
    p.add_argument('--split', choices=['validation', 'test'], default='validation')
    p.add_argument('--output', type=Path, required=True, help='New directory; never overwritten')
    p.add_argument('--capacities', default='8,64,256')
    p.add_argument('--policies', default=','.join(POLICIES))
    p.add_argument('--l-max', type=int, default=6)
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument('--skip-residency', action='store_true')
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f'Refusing to overwrite {args.output}')
    policies = [x for x in args.policies.split(',') if x]
    if set(policies) - set(POLICIES):
        p.error(f'Unknown policies {set(policies) - set(POLICIES)}')
    capacities = [int(x) for x in args.capacities.split(',') if x]
    started = time.time()
    data = load_dataset(args.dataset)
    train, evaluation = split_masks(data, args.split)
    rows, segments = evaluation_rows(data, evaluation, 0)
    routing, labels = data['routing'][rows], data['Y'][rows]
    print(f'{args.split}: {len(segments)} requests, {len(rows)} passes', flush=True)

    prior = LayerPrior().fit(data['routing'][train])
    train_rows = np.flatnonzero(train)
    local_train = {int(g): i for i, g in enumerate(train_rows)}
    train_occ = occurrence_scores(data['routing'][train_rows])
    train_segments = [[local_train[int(g)] for g in s] for s in request_segments(data, train)]
    eamc = EAMC(request_matrices(train_occ, train_segments), prior.distribution)
    history = history_before_pass(occurrence_scores(routing), segments)
    model = MoEInfinity(eamc, history, l_max=args.l_max)
    print(f'EAMC: {len(eamc.matrices)} training requests; passes with no history: '
          f'{int((~model.has_history).sum())}', flush=True)

    previous, _ = history_links(data)
    local = {int(g): i for i, g in enumerate(rows)}
    prev_local = np.array([local.get(int(previous[g]), -1) if previous[g] >= 0 else -1 for g in rows])
    pass_scores = {'previous_pass': previous_pass_scores(routing, prev_local, prior),
                   'oracle': oracle_scores(routing),
                   'ridge': draft_scores(CHECKPOINTS['ridge'], data['X'][rows]),
                   'moeinf': model.pass_scores()}
    pass_scores['moeinf_layer'] = pass_scores['moeinf']

    prediction = []
    for name in ('previous_pass', 'ridge', 'oracle', 'moeinf'):
        prediction.append(dict(predictor=name, kind='whole-pass (before the pass)', horizon='',
                               **metrics(pass_scores[name], labels, routing, 0)))
    for h in (1, 2, 4, 6):
        prediction.append(dict(predictor='moeinf_layer', kind='re-matched at layer l-h', horizon=h,
                               **metrics(model.batch_scores(h), labels, routing, 0)))
    for r in prediction:
        print(f"{r['predictor']:14s} h={r['horizon']!s:3s} R@8 {r['recall8']:.4f} R@16 {r['recall16']:.4f} "
              f"Occ@8 {r['occurrence8']:.4f}", flush=True)
    args.output.mkdir(parents=True)
    write_json(args.output / 'prediction.json', prediction)
    write_csv(args.output / 'prediction.csv', prediction)
    config = dict({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  dataset_sha256=sha256(args.dataset), requests=len(segments), passes=len(rows),
                  eamc_requests=len(eamc.matrices), passes_without_history=int((~model.has_history).sum()),
                  git_commit=subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True,
                                            text=True).stdout.strip(),
                  python=sys.version, platform=platform.platform(),
                  notes='Residency time is the fitted midterm cost model, not a measurement. '
                        'See baselines/moeinf/predictor.py for adaptations.')
    write_json(args.output / 'config.json', config)

    residency = []
    if not args.skip_residency:
        _SHARED.update(routing=routing, segments=segments, pass_scores=pass_scores, model=model)
        jobs = [(pol, c) for c in capacities for pol in policies]
        ctx = multiprocessing.get_context('fork')
        with ProcessPoolExecutor(args.workers, mp_context=ctx) as pool:
            futures = [pool.submit(_job, *j) for j in jobs]
            for f in futures:
                r = f.result(); residency.append(r)
                print(f"S={r['capacity']} {r['policy']}: loads/pass {r['loads_per_pass']:.1f} "
                      f"hit {r['hit_rate']:.3f} {r['seconds']:.0f}s", flush=True)
        for r in residency:
            demand = next((d for d in residency if d['policy'] == 'demand' and d['capacity'] == r['capacity']), None)
            if demand:
                r['model_ms_vs_demand'] = r['model_ms'] / demand['model_ms']
                if r['speculative_loads']:
                    r['misses_avoided_per_prefetch'] = (demand['misses'] - r['misses']) / r['speculative_loads']
            cost = r.pop('cost_model')
            r.update(breakeven_misses_per_prefetch=cost['ms_per_speculative_load'] / cost['ms_per_mandatory_load'],
                     cost_coefficients=cost['coefficients'])
        write_json(args.output / 'residency.json', residency)
        write_csv(args.output / 'residency.csv', residency)
    write_json(args.output / 'complete.json', dict(seconds=time.time() - started))
    print(f'Wrote {args.output}', flush=True)


if __name__ == '__main__':
    main()
