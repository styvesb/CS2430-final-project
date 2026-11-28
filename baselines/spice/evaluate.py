"""Phase 0: draft-side (ours) vs SPICE-style target-side prediction, offline.

CPU only; loads no model, vLLM or GPU. Two outputs:
1. Prediction quality (Recall@8/16, occurrence@8) for whole-pass predictors and
   for layer-ahead predictors at fixed horizons 1..l_max.
2. Trace-driven residency simulation through the live scheduler/cache code at
   several capacities, with the midterm's fitted cost model (not measured time).

Fitted statistics use the training split only. Validation is the default;
run --split test once, after every choice is frozen on validation.

  OPENBLAS_NUM_THREADS=4 python -m baselines.spice.evaluate \
      --output experiments/spice_phase0_validation_v1
"""
import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

from dataset_utils import history_links, load_dataset, request_segments, split_masks
from prediction.scaling import Metrics, predictor_from_checkpoint, preprocess

from .predictors import (AnchorRepeat, LayerPrior, PrecomputedLayerAhead, Transition,
                         anchor_repeat_batch_scores, occurrence_scores, oracle_scores, previous_pass_scores)
from .simulate import simulate

DATASET = 'experiments/vpr_merged_20261106_v1/eagle3_expert_demand_v3.npz'
SCALING = 'experiments/vpr_prediction_scaling_20261106_v2'
CHECKPOINTS = dict(ridge=f'{SCALING}/1463/ridge_best.npz', mlp=f'{SCALING}/1463/mlp_best.npz')
# Validation Recall@8 recorded by the scaling study; reproduced as a pipeline check.
RECORDED_VALIDATION_RECALL8 = dict(ridge=0.43463756710366025)
POLICIES = ('demand', 'prior', 'previous_pass', 'ridge', 'mlp', 'oracle',
            'spice_repeat', 'spice_transition', 'mlp+transition')
SPICE_POLICIES = ('spice', 'mlp+spice')     # need --spice-predictions (Phase 2 draft)
LAYER_AHEAD = {'spice_repeat': 'repeat', 'spice_transition': 'transition', 'mlp+transition': 'transition',
               'spice': 'spice', 'mlp+spice': 'spice'}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=Path, default=Path(DATASET))
    p.add_argument('--split', choices=['validation', 'test'], default='validation')
    p.add_argument('--output', type=Path, required=True, help='New directory; never overwritten')
    p.add_argument('--policies', default=None,
                   help='Default: all Phase 0 policies, plus spice and mlp+spice when --spice-predictions is given')
    p.add_argument('--spice-predictions', type=Path, default=None,
                   help='predict.py output for this split (SPICE draft layer-ahead scores)')
    p.add_argument('--capacities', default='8,64,256')
    p.add_argument('--ridge-checkpoint', type=Path, default=Path(CHECKPOINTS['ridge']))
    p.add_argument('--mlp-checkpoint', type=Path, default=Path(CHECKPOINTS['mlp']))
    p.add_argument('--lookahead', type=int, default=4, help='Scheduler protection window (live: 4)')
    p.add_argument('--k', type=int, default=8, help='Predicted experts per layer (live: 8)')
    p.add_argument('--l-min', default='2',
                   help='SPICE minimum depth (their trace-eval default); comma list sweeps')
    p.add_argument('--l-max', type=int, default=6, help='SPICE maximum depth (their default)')
    p.add_argument('--tau', default='0.7', help='SPICE confidence threshold (their default); comma list sweeps')
    p.add_argument('--layer-update', default='replace',
                   help="Re-anchoring: 'replace' (published SPICE) or 'union' (keep earlier anchors' "
                        'selections); comma list sweeps')
    p.add_argument('--alpha', type=float, default=1.0, help='Transition ridge strength')
    p.add_argument('--limit-requests', type=int, default=0,
                   help='Use only the first N evaluation requests (workload order); 0 = all')
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument('--skip-residency', action='store_true')
    p.add_argument('--strict-families', action='store_true')
    args = p.parse_args(argv)
    if args.policies is None:
        args.policies = list(POLICIES) + (list(SPICE_POLICIES) if args.spice_predictions else [])
    else:
        args.policies = [x for x in args.policies.split(',') if x]
    if set(args.policies) & set(SPICE_POLICIES) and not args.spice_predictions:
        p.error('spice policies need --spice-predictions')
    args.capacities = [int(x) for x in args.capacities.split(',') if x]
    unknown = set(args.policies) - set(POLICIES) - set(SPICE_POLICIES)
    if unknown:
        p.error(f'Unknown policies: {sorted(unknown)}')
    if any(c < 8 for c in args.capacities):
        p.error('Capacity must hold one token (>= 8)')
    args.l_min = [int(x) for x in args.l_min.split(',') if x]
    args.tau = [float(x) for x in args.tau.split(',') if x]
    args.layer_update = [x for x in args.layer_update.split(',') if x]
    if not args.l_min or not all(1 <= m <= args.l_max for m in args.l_min):
        p.error('Need 1 <= l_min <= l_max')
    if not args.tau or set(args.layer_update) - {'replace', 'union'} or not args.layer_update:
        p.error("Need tau values and layer updates from {'replace', 'union'}")
    return args


def layer_ahead_settings(args):
    """Every (tau, l_min, update) combination; one simulation each per layer-ahead policy."""
    return [dict(tau=t, l_min=m, update=u) for u in args.layer_update for m in args.l_min for t in args.tau]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(2 ** 20), b''):
            h.update(block)
    return h.hexdigest()


def _plain(value):
    """json default: NumPy scalars/arrays to Python values."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f'Not JSON serializable: {type(value).__name__}')


def write_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=_plain) + '\n')
    os.replace(temporary, path)


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    temporary = path.with_name(path.name + '.tmp')
    with open(temporary, 'w', newline='') as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def evaluation_rows(data, evaluation, limit):
    """Global row indices of the evaluation split, optionally first N requests only."""
    segments = list(request_segments(data, evaluation))
    if limit:
        keep = list(dict.fromkeys(data['prompt_ids'][s[0]] for s in segments))[:limit]
        segments = [s for s in segments if data['prompt_ids'][s[0]] in set(keep)]
    rows = np.concatenate(segments)
    local = {int(g): i for i, g in enumerate(rows)}
    return rows, [[local[int(g)] for g in s] for s in segments]


def load_spice_predictions(path, rows, split):
    """PrecomputedLayerAhead over the evaluation rows (local order); every row must be covered."""
    with np.load(path, allow_pickle=False) as d:
        report = json.loads(str(d['report_json']))
        if report['split'] != split:
            raise SystemExit(f"SPICE predictions are for {report['split']}, not {split}")
        where = {int(g): i for i, g in enumerate(d['rows'])}
        missing = [int(g) for g in rows if int(g) not in where]
        if missing:
            raise SystemExit(f'SPICE predictions miss {len(missing)} evaluation rows, e.g. {missing[:3]}')
        order = np.asarray([where[int(g)] for g in rows])
        draft = PrecomputedLayerAhead(d['scores'][order], d['confidence'][order])
    return draft, dict(report, path=str(path), sha256=sha256(path))


def draft_scores(checkpoint, x):
    fn, scaler = predictor_from_checkpoint(checkpoint)
    out = np.empty((len(x), 48, 128), np.float32)
    for i in range(0, len(x), 512):
        out[i:i + 512] = fn(preprocess(x[i:i + 512], scaler)).reshape(-1, 48, 128)
    if not np.isfinite(out).all():
        raise ValueError(f'Nonfinite draft predictions from {checkpoint}')
    return out


def metrics(scores, labels, routing, first_layer=0):
    m = Metrics()
    for i in range(0, len(scores), 512):
        m.add(scores[i:i + 512], labels[i:i + 512], routing[i:i + 512])
    result = m.result()
    c = {k: np.asarray(v)[first_layer:] for k, v in result['counts'].items()}
    return dict(recall8=c['h8'].sum() / c['needed'].sum(), recall16=c['h16'].sum() / c['needed'].sum(),
                occurrence8=c['occ'].sum() / c['total'].sum(),
                oracle_occurrence8=c['oracle'].sum() / c['total'].sum(),
                layers=f'{first_layer}-47')


_SHARED = {}


def _job(policy, capacity, setting=None):
    import torch
    torch.set_num_threads(1)
    s = _SHARED
    layer_ahead = {'repeat': s['repeat'], 'transition': s['transition'],
                   'spice': s.get('spice')}.get(LAYER_AHEAD.get(policy))
    start = time.perf_counter()
    result = simulate(s['routing'], s['segments'], capacity=capacity,
                      pass_scores=s['pass_scores'].get(policy), layer_ahead=layer_ahead,
                      lookahead=s['args'].lookahead, predicted_per_layer=s['args'].k, **(setting or {}))
    return dict(policy=policy, **(setting or {}), seconds=time.perf_counter() - start, **result)


def _label(r):
    if 'tau' not in r:
        return r['policy']
    return f"{r['policy']}[tau={r['tau']},l_min={r['l_min']},{r['update']}]"


def main(argv=None):
    args = parse_args(argv)
    if args.output.exists():
        raise SystemExit(f'Refusing to overwrite {args.output}; choose a new directory')
    started = time.time()
    data = load_dataset(args.dataset, strict_families=args.strict_families)
    train, evaluation = split_masks(data, args.split)
    rows, segments = evaluation_rows(data, evaluation, args.limit_requests)
    routing, labels = data['routing'][rows], data['Y'][rows]
    print(f'{args.split}: {len(segments)} requests, {len(rows)} passes; train passes {train.sum()}', flush=True)

    prior = LayerPrior().fit(data['routing'][train])
    transition = Transition(prior, l_max=args.l_max, alpha=args.alpha).fit(data['routing'][train])
    repeat = AnchorRepeat(prior, l_max=args.l_max)

    previous, _ = history_links(data)
    local = {int(g): i for i, g in enumerate(rows)}
    previous_local = np.array([local.get(int(previous[g]), -1) if previous[g] >= 0 else -1 for g in rows])
    pass_scores = {'prior': prior.pass_scores(len(rows)),
                   'previous_pass': previous_pass_scores(routing, previous_local, prior),
                   'oracle': oracle_scores(routing)}
    checkpoints = {}
    for head in ('ridge', 'mlp'):
        path = getattr(args, f'{head}_checkpoint')
        if head in args.policies or (head == 'mlp' and {'mlp+transition', 'mlp+spice'} & set(args.policies)):
            pass_scores[head] = draft_scores(path, data['X'][rows])
            checkpoints[head] = dict(path=str(path), sha256=sha256(path))
    pass_scores['spice_repeat'] = pass_scores['spice_transition'] = pass_scores['prior']
    if 'mlp' in pass_scores:
        pass_scores['mlp+transition'] = pass_scores['mlp+spice'] = pass_scores['mlp']
    spice_draft, spice_report = None, {}
    if args.spice_predictions:
        spice_draft, spice_report = load_spice_predictions(args.spice_predictions, rows, args.split)
        pass_scores['spice'] = pass_scores['prior']     # SPICE's pass-start fallback, as for spice_transition

    # 1. Offline prediction quality.
    prediction = []
    for name in ('prior', 'previous_pass', 'ridge', 'mlp', 'oracle'):
        if name in pass_scores:
            for first in (0, args.l_max):
                prediction.append(dict(predictor=name, kind='whole-pass (before the pass)', horizon='',
                                       **metrics(pass_scores[name], labels, routing, first)))
    for h in range(1, args.l_max + 1):
        for name, scores in (('spice_transition', transition.batch_scores(routing, h)),
                             ('spice_repeat', anchor_repeat_batch_scores(routing, prior, h))):
            for first in (0, args.l_max):
                prediction.append(dict(predictor=name, kind='layer-ahead (target side)', horizon=h,
                                       **metrics(scores, labels, routing, first)))
    if spice_draft is not None:
        for h in range(1, spice_draft.l_max + 1):
            for first in (0, args.l_max):
                prediction.append(dict(predictor='spice', kind='layer-ahead (target side, SPICE draft)',
                                       horizon=h, **metrics(spice_draft.batch_scores(prior, h), labels,
                                                            routing, first)))
    reproduction = {}
    if 'ridge' in pass_scores and args.split == 'validation' and not args.limit_requests:
        got = next(r['recall8'] for r in prediction if r['predictor'] == 'ridge' and r['layers'] == '0-47')
        reproduction = dict(ridge_validation_recall8=got, recorded=RECORDED_VALIDATION_RECALL8['ridge'],
                            reproduced=abs(got - RECORDED_VALIDATION_RECALL8['ridge']) < 1e-4)
        print(f"Ridge validation R@8 {got:.6f} (recorded {RECORDED_VALIDATION_RECALL8['ridge']:.6f})", flush=True)
        if not reproduction['reproduced']:
            raise SystemExit('Ridge validation Recall@8 differs from the scaling study; check inputs')

    args.output.mkdir(parents=True)
    config = dict({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  dataset_sha256=sha256(args.dataset), checkpoints=checkpoints,
                  requests=len(segments), passes=len(rows), train_passes=int(train.sum()),
                  git_commit=subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True,
                                            text=True).stdout.strip(),
                  python=sys.version, platform=platform.platform(), numpy=np.__version__,
                  reproduction=reproduction, spice_predictions=spice_report,
                  notes='Residency latency is the fitted midterm cost model, not a measurement.')
    write_json(args.output / 'config.json', config)
    write_json(args.output / 'prediction.json', prediction)
    write_csv(args.output / 'prediction.csv', prediction)

    # 2. Trace-driven residency simulation.
    residency = []
    if not args.skip_residency:
        _SHARED.update(routing=routing, segments=segments, pass_scores=pass_scores,
                       repeat=repeat, transition=transition, spice=spice_draft, args=args)
        settings = layer_ahead_settings(args)
        jobs = [(p, c, s) for c in args.capacities for p in args.policies
                for s in (settings if p in LAYER_AHEAD else [None])]
        context = multiprocessing.get_context('fork') if 'fork' in multiprocessing.get_all_start_methods() else None
        if args.workers > 1 and context is not None:
            with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
                futures = [pool.submit(_job, *job) for job in jobs]
                for future in futures:
                    residency.append(future.result())
                    r = residency[-1]
                    print(f"S={r['capacity']} {_label(r)}: loads/pass {r['loads_per_pass']:.1f}, "
                          f"hit {r['hit_rate']:.3f}, {r['seconds']:.0f}s", flush=True)
        else:
            residency = [_job(*job) for job in jobs]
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

    write_json(args.output / 'complete.json', dict(seconds=time.time() - started,
                                                   files=sorted(p.name for p in args.output.iterdir())))
    print(f'Wrote {args.output}', flush=True)


if __name__ == '__main__':
    main()
