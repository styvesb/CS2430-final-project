"""Replay sweep for the adaptive scheduler policies (ideas 1-4) on the validation split. CPU only.

Time is the fitted midterm cost model (not measured; 256 slots use the 64-slot coefficients). Calibration is
cross-fitted by request (2 folds over the validation requests) so no request is scored with a calibrator that saw it;
the reuse table is fitted on training requests only. Policies:
  demand / demand+enu            no prediction; LRU (default) or expected-next-use eviction
  ridge[...]                      the draft Ridge head, K per layer, optional raw-score threshold
  adaptive(m=..,v=..,la=..)       calibrated cost-aware admission (margin m, victim weight v, lookahead la)
  adaptive+ctrl(target=..)        the same with the online precision controller
Any policy can add '+enu'.

  .venv/bin/python -m baselines.policy.replay --suite core --output experiments/policy_replay_core_v1
"""
import argparse
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from baselines.spice.evaluate import CHECKPOINTS, DATASET, draft_scores, evaluation_rows, sha256, write_csv, write_json
from baselines.spice.simulate import COST_MODEL_MS, simulate
from dataset_utils import load_dataset, request_segments, split_masks
from residency.adaptive import AdaptiveConfig

from .fit import cross_fit_folds, fit_calibrator, fit_reuse_table, reliability

_S = {}
CONTROLLER = dict(eta=0.05, smoothing=0.7, margin_min=-0.1, margin_max=0.15, min_loads=8)


def head_scores(head, x):
    if head == 'residual':
        from .residual_head import residual_scores
        return residual_scores(x)
    return draft_scores(CHECKPOINTS['ridge'], x)


def cost_ratio(capacity):
    miss, prefetch = COST_MODEL_MS.get(capacity, COST_MODEL_MS[64])
    return prefetch / miss


def suite_specs(name):
    base = {'demand': dict(), 'demand+enu': dict(enu=True),
            'ridge K=8': dict(scores=True), 'ridge K=8 +enu': dict(scores=True, enu=True),
            'ridge K=8 raw>=0.8': dict(scores=True, min_score=0.8)}
    adapt = lambda m=0.0, v=1.0, la=None, enu=False, ctrl=None: dict(
        scores=True, adapt=dict(margin=m, victim_weight=v, lookahead=la, controller=ctrl), enu=enu)
    if name == 'core':          # ideas 1 and 2
        specs = dict(base)
        for m in (-0.05, 0.0, 0.05, 0.1):
            for v in (0.0, 1.0):
                specs[f'adaptive(m={m},v={v})'] = adapt(m, v)
        specs['adaptive(m=0.0,v=1.0) +enu'] = adapt(0.0, 1.0, enu=True)
        specs['adaptive(m=0.05,v=1.0) +enu'] = adapt(0.05, 1.0, enu=True)
        return specs
    if name == 'core2':         # victim-term weight and ENU combinations, tuned on 64/256 slots
        specs = {'demand': dict(), 'demand+enu': dict(enu=True),
                 'demand+enu d=0.8': dict(enu=True, decay=0.8), 'demand+enu d=0.95': dict(enu=True, decay=0.95)}
        for v in (0.1, 0.25, 0.5):
            specs[f'adaptive(m=0.0,v={v})'] = adapt(0.0, v)
        for v in (0.0, 0.1, 0.25, 0.5):
            specs[f'adaptive(m=0.0,v={v}) +enu'] = adapt(0.0, v, enu=True)
        return specs
    if name == 'ideas34':       # ideas 3 and 4 on the best base found by core/core2: ENU eviction + calibrated admission, v=0.1
        specs = {'demand': dict(), 'demand+enu': dict(enu=True), 'adaptive(m=0.0,v=0.1) +enu': adapt(0.0, 0.1, enu=True)}
        for la in (1, 2, 3, 6, 8):
            specs[f'adaptive(m=0.0,v=0.1,la={la}) +enu'] = adapt(0.0, 0.1, la, enu=True)
        for target in (0.88, 0.92, 0.95):
            specs[f'adaptive+ctrl(target={target},v=0.1) +enu'] = adapt(0.0, 0.1, enu=True, ctrl=dict(CONTROLLER, target=target))
        specs['adaptive+ctrl(target=0.92,eta=0.15,v=0.1) +enu'] = adapt(0.0, 0.1, enu=True, ctrl=dict(CONTROLLER, target=0.92, eta=0.15))
        return specs
    if name == 'final':         # frozen comparison with per-request loads (bootstrap), validation and test
        return {'demand': dict(), 'demand+enu': dict(enu=True), 'ridge K=8': dict(scores=True),
                'ridge K=8 +enu': dict(scores=True, enu=True), 'adaptive(m=0.0,v=0.1)': adapt(0.0, 0.1),
                'adaptive(m=0.0,v=0.1) +enu': adapt(0.0, 0.1, enu=True),
                'adaptive(m=0.0,v=0.1,la=1) +enu': adapt(0.0, 0.1, 1, enu=True)}
    if name == 'window':        # idea 3
        specs = {'demand': dict()}
        for la in (1, 2, 3, 4, 6, 8):
            specs[f'ridge K=8 la={la}'] = dict(scores=True, lookahead=la)
            specs[f'adaptive(m=0.0,v=1.0,la={la})'] = adapt(0.0, 1.0, la)
        return specs
    if name == 'controller':    # idea 4
        specs = {'demand': dict(), 'adaptive(m=0.0,v=1.0)': adapt(0.0, 1.0)}
        for target in (0.88, 0.92, 0.95):
            specs[f'adaptive+ctrl(target={target})'] = adapt(0.0, 1.0, ctrl=dict(CONTROLLER, target=target))
        specs['adaptive+ctrl(target=0.92,eta=0.15)'] = adapt(0.0, 1.0, ctrl=dict(CONTROLLER, target=0.92, eta=0.15))
        return specs
    raise ValueError(name)


def _job(label, capacity):
    import torch
    torch.set_num_threads(1)
    s, spec = _S, _S['specs'][label]
    adaptive = None
    if 'adapt' in spec:
        a = spec['adapt']
        make = lambda fold: AdaptiveConfig(s['calibrators'][fold], s['reuse'], cost_ratio=cost_ratio(capacity),
                                           margin=a['margin'], victim_weight=a['victim_weight'], lookahead=a['lookahead'],
                                           controller=a['controller'], name=label)
        adaptive = lambda index: make(s['fold'][index])
    start = time.perf_counter()
    r = simulate(s['routing'], s['segments'], capacity=capacity, per_segment=True, pass_scores=s['scores'] if spec.get('scores') else None,
                 lookahead=spec.get('lookahead') or 4, predicted_per_layer=8, adaptive=adaptive,
                 prefetch_min_score=spec.get('min_score'), eviction_rule='enu' if spec.get('enu') else None, eviction_decay=spec.get('decay'))
    return dict(policy=label, seconds=time.perf_counter() - start, **r)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=Path, default=Path(DATASET))
    p.add_argument('--suite', required=True, choices=['core', 'core2', 'ideas34', 'final', 'window', 'controller'])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--split', choices=['validation', 'test'], default='validation')
    p.add_argument('--policies', default=None, help="';'-separated suite policy names (required for --split test: frozen)")
    p.add_argument('--capacities', default='8,64,256')
    p.add_argument('--workers', type=int, default=12)
    p.add_argument('--head', choices=['ridge', 'residual'], default='residual',
                   help='draft head whose scores drive prediction/calibration (default: the whole-pass residual MLP; --head ridge reproduces the earlier Ridge results)')
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f'Refusing to overwrite {args.output}')
    if args.split == 'test' and not args.policies:
        p.error('--split test needs an explicit, frozen --policies list')
    data = load_dataset(args.dataset)
    train, evaluation = split_masks(data, args.split)
    rows, segments = evaluation_rows(data, evaluation, 0)
    routing, labels = data['routing'][rows], data['Y'][rows].astype(bool)
    scores = head_scores(args.head, data['X'][rows])
    # reuse table: training requests only
    train_rows = np.flatnonzero(train); local = {int(g): i for i, g in enumerate(train_rows)}
    train_segments = [[local[int(g)] for g in sg] for sg in request_segments(data, train)]
    reuse, reuse_counts = fit_reuse_table(data['routing'][train_rows], train_segments)
    if args.split == 'validation':       # calibrators: 2 folds over validation requests (cross-fitted)
        fold = cross_fit_folds(segments, 2)
        row_fold = np.zeros(len(rows), int)
        for f, sg in zip(fold, segments):
            row_fold[sg] = f
        calibrators = [fit_calibrator(scores, labels, np.flatnonzero(row_fold != k)) for k in range(2)]
        ece = [reliability(calibrators[k], scores[row_fold == k], labels[row_fold == k])[0] for k in range(2)]
    else:                                # test: one calibrator fitted on ALL validation passes (as the live artifact)
        _, val_eval = split_masks(data, 'validation')
        val_rows, _ = evaluation_rows(data, val_eval, 0)
        val_scores = head_scores(args.head, data['X'][val_rows])
        calibrators = [fit_calibrator(val_scores, data['Y'][val_rows].astype(bool))]
        fold = np.zeros(len(segments), int)
        ece = [reliability(calibrators[0], scores, labels)[0]]
    print(f'reuse table {np.round(reuse, 3).tolist()}  cross-fit calibration ECE on held-out fold {np.round(ece, 4).tolist()}',
          flush=True)
    specs = suite_specs(args.suite)
    if args.policies:
        wanted = [x for x in args.policies.split(';') if x]
        if 'demand' not in wanted:
            wanted = ['demand'] + wanted
        missing = set(wanted) - set(specs)
        if missing:
            raise SystemExit(f'Unknown policies {missing}')
        specs = {k: specs[k] for k in wanted}
    _S.update(routing=routing, segments=segments, scores=scores, specs=specs, calibrators=calibrators,
              reuse=reuse, fold=fold)
    caps = [int(x) for x in args.capacities.split(',')]
    out = []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('fork')) as pool:
        for f in [pool.submit(_job, l, c) for c in caps for l in specs]:
            r = f.result(); out.append(r)
            print(f"S={r['capacity']} {r['policy']}: loads/pass {r['loads_per_pass']:.1f} {r['seconds']:.0f}s", flush=True)
    for r in out:
        d = next(x for x in out if x['policy'] == 'demand' and x['capacity'] == r['capacity'])
        r['model_ms_vs_demand'] = r['model_ms'] / d['model_ms']
        r['prefetches_per_pass'] = r['speculative_loads'] / r['passes']
        if r['speculative_loads']:
            r['misses_avoided_per_prefetch'] = (d['misses'] - r['misses']) / r['speculative_loads']
        r.pop('cost_model')
    args.output.mkdir(parents=True)
    write_json(args.output / 'residency.json', out); write_csv(args.output / 'residency.csv', out)
    write_json(args.output / 'config.json', dict({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               dataset_sha256=sha256(args.dataset), passes=len(rows), reuse_table=reuse, reuse_counts=reuse_counts,
               calibration_ece_heldout_fold=ece, note='time = fitted midterm cost model; 256 slots extrapolated'))
    print('Wrote', args.output)


if __name__ == '__main__':
    main()
