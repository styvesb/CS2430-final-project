"""Offline: recency-weighted history and draft+history blends, tuned on validation; precision at budget.

  .venv/bin/python -m baselines.history.evaluate --output experiments/history_offline_validation_v1

Tuning (beta, w) uses validation only. --split test needs the frozen --beta/--w and is run once.
"""
import argparse
import itertools
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from baselines.spice.evaluate import CHECKPOINTS, DATASET, draft_scores, evaluation_rows, metrics, sha256, write_csv, write_json
from baselines.spice.predictors import LayerPrior
from dataset_utils import load_dataset, split_masks

from .predictors import blend, ema_union

BETAS = (0.0, 0.3, 0.5, 0.7, 0.85, 0.95)
WEIGHTS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
BUDGETS = (2, 4, 6, 8, 12, 16)
THRESHOLDS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)


def precision_at_budget(scores, labels):
    """Per budget K: precision (hits / K) and recall (hits / needed) of the top-K per layer."""
    order = np.argsort(-scores, axis=-1, kind='stable')[..., :max(BUDGETS)]
    hit = np.take_along_axis(labels.astype(bool), order, -1)
    needed = labels.sum()
    return [dict(budget=k, precision=hit[..., :k].sum() / (hit.shape[0] * 48 * k),
                 recall=hit[..., :k].sum() / needed) for k in BUDGETS]


def threshold_curve(scores, labels, k=8):
    """Prefetch only the top-k experts whose score >= tau: volume and precision."""
    order = np.argsort(-scores, axis=-1, kind='stable')[..., :k]
    top = np.take_along_axis(scores, order, -1)
    hit = np.take_along_axis(labels.astype(bool), order, -1)
    rows = []
    for tau in THRESHOLDS:
        keep = top >= tau
        n = keep.sum()
        rows.append(dict(tau=tau, prefetched_per_layer_pass=n / (hit.shape[0] * 48),
                         precision=(hit & keep).sum() / max(n, 1), recall=(hit & keep).sum() / labels.sum()))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=Path, default=Path(DATASET))
    p.add_argument('--split', choices=['validation', 'test'], default='validation')
    p.add_argument('--head', choices=['ridge', 'mlp'], default='ridge')
    p.add_argument('--beta', type=float); p.add_argument('--w', type=float)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(argv)
    if args.split == 'test' and (args.beta is None or args.w is None):
        p.error('--split test needs frozen --beta and --w')
    if args.output.exists():
        raise SystemExit(f'Refusing to overwrite {args.output}')
    data = load_dataset(args.dataset)
    train, evaluation = split_masks(data, args.split)
    rows, segments = evaluation_rows(data, evaluation, 0)
    routing, labels = data['routing'][rows], data['Y'][rows]
    prior = LayerPrior().fit(data['routing'][train])
    draft = draft_scores(CHECKPOINTS[args.head], data['X'][rows])
    print(f'{args.split}: {len(rows)} passes; draft 8th-best score mean '
          f'{np.sort(draft, -1)[..., -8].mean():.3f}', flush=True)
    betas = [args.beta] if args.beta is not None else BETAS
    weights = [args.w] if args.w is not None else WEIGHTS
    results, cache = [], {}
    def add(name, scores, **kw):
        results.append(dict(predictor=name, **kw, **metrics(scores, labels, routing, 0)))
        r = results[-1]
        print(f"{name:26s} {kw} R@8 {r['recall8']:.4f} R@16 {r['recall16']:.4f} Occ@8 {r['occurrence8']:.4f}", flush=True)
    add(args.head, draft)
    for beta in betas:
        cache[beta] = ema_union(labels, segments, beta)
        add('history_only', cache[beta] + 1e-6 * prior.distribution[None], beta=beta)
        for w in weights:
            add(f'{args.head}+history', blend(draft, cache[beta], w), beta=beta, w=w)
    blends = [r for r in results if '+' in r['predictor']]
    best = max(blends, key=lambda r: (r['recall8'], r['occurrence8']))
    best_hist = max([r for r in results if r['predictor'] == 'history_only'], key=lambda r: (r['recall8'], r['occurrence8']))
    print('best blend', {k: best[k] for k in ('beta', 'w', 'recall8')}, '| best history only',
          {k: best_hist[k] for k in ('beta', 'recall8')}, flush=True)
    chosen = best_blend = blend(draft, cache[best['beta']], best['w'])
    budget = {name: precision_at_budget(s, labels) for name, s in
              [(args.head, draft), ('history_only', cache[best_hist['beta']] + 1e-6 * prior.distribution[None]),
               ('blend', chosen)]}
    curve = {name: threshold_curve(s, labels) for name, s in [(args.head, draft), ('blend', chosen)]}
    args.output.mkdir(parents=True)
    write_json(args.output / 'grid.json', results); write_csv(args.output / 'grid.csv', results)
    write_json(args.output / 'precision_at_budget.json', budget)
    write_json(args.output / 'threshold_curve.json', curve)
    write_json(args.output / 'selection.json', dict(split=args.split, head=args.head, best_blend=best,
                                                    best_history_only=best_hist, selected_on='validation Recall@8'))
    write_json(args.output / 'config.json', dict(
        {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        dataset_sha256=sha256(args.dataset), passes=len(rows), betas=betas, weights=weights,
        git_commit=subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip(),
        python=sys.version))
    for name, rows_ in budget.items():
        print(name, ' '.join(f"K={r['budget']}:{r['precision']:.3f}" for r in rows_))
    for name, rows_ in curve.items():
        print(name, 'tau->(prefetch/layer, precision):',
              ' '.join(f"{r['tau']}:({r['prefetched_per_layer_pass']:.1f},{r['precision']:.2f})" for r in rows_))


if __name__ == '__main__':
    main()
