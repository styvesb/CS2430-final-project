"""Train the learned time-to-next-use scorers (CPU). Heads, history and scorers use TRAINING requests only.

Steps: (1) split training requests into 4 folds by topic family; per fold fit the current-pass and next-pass ridge heads on the
other folds and score the held-out fold (out-of-fold draft scores), keep the 4 heads for serving; (2) walk every training request,
build AHEAD / RAN feature tables with the same HistoryState the scheduler uses, label with the exact idle-pass counts;
(3) fit Poisson gradient-boosted regressors (a model trained without fold 3 is evaluated on fold 3, then refit on all folds).

  .venv/bin/python -m baselines.policy.learned_train --output experiments/draft_evict_v1/learned
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

from baselines.spice.evaluate import DATASET, sha256
from baselines.spice.predictors import occurrence_scores
from dataset_utils import load_dataset, request_segments, split_masks

from .learned_evict import (AHEAD_FEATURES, AHEAD_FEATURES_V2, KEYS, RAN_FEATURES, RAN_FEATURES_V2, HistoryState,
                            next_use_labels)
from .next_pass import fit_ridge, standardize

LAMBDA = 0.3
TOPIC_LAMBDA = 30.0      # the EMA features are smooth and collinear: a stronger penalty than for the single-pass heads (not tuned)
TOPIC_DECAY, TOPIC_HORIZON = 0.9, 8


def ema_features(x):
    """EMA (decay 0.9) of standardized draft states over the passes of one request, rows in order."""
    out = np.empty_like(x); e = np.zeros(x.shape[1], np.float32)
    for i in range(len(x)):
        e = TOPIC_DECAY * e + (1 - TOPIC_DECAY) * x[i]; out[i] = e
    return out


def horizon_labels(occ):
    """Share of the next TOPIC_HORIZON passes (fewer at the end) that use each key; rows without a successor get NaN."""
    T = len(occ); c = np.concatenate([np.zeros((1, occ.shape[1]), np.float32), np.cumsum(occ, 0, dtype=np.float32)])
    out = np.full(occ.shape, np.nan, np.float32)
    for t in range(T - 1):
        hi = min(T, t + 1 + TOPIC_HORIZON); out[t] = (c[hi] - c[t + 1]) / (hi - t - 1)
    return out


def poisson_deviance(y, mu):
    mu = np.clip(mu, 1e-6, None); y = y.astype(np.float64)
    term = np.where(y > 0, y * np.log(np.clip(y, 1e-12, None) / mu), 0.0)
    return float(2 * np.mean(term - (y - mu)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=Path, default=Path(DATASET)); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--folds', type=int, default=4); p.add_argument('--seed', type=int, default=2430)
    p.add_argument('--keys-uniform', type=int, default=40); p.add_argument('--keys-recent', type=int, default=40)
    p.add_argument('--max-iter', type=int, default=250)
    p.add_argument('--version', choices=['v1', 'v2'], default='v1'); p.add_argument('--holdout-fold', type=int, default=3)
    p.add_argument('--limit-segments', type=int, default=0, help='smoke test: keep this many evenly spaced training requests')
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f'Refusing to overwrite {args.output}')
    args.output.mkdir(parents=True)
    t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:6.0f}s]', *a, flush=True)
    torch.set_num_threads(8)
    data = load_dataset(args.dataset)
    train, _ = split_masks(data, 'validation')
    segments = [np.asarray(s) for s in request_segments(data, train) if len(s) > 2]
    if args.limit_segments:
        segments = segments[::max(1, len(segments) // args.limit_segments)]
    fam = data['topic_families']
    families = sorted({fam[s[0]] for s in segments})
    order = np.random.default_rng(args.seed).permutation(len(families))
    fold_of_family = {families[i]: k % args.folds for k, i in enumerate(order)}
    seg_fold = np.array([fold_of_family[fam[s[0]]] for s in segments])
    log('segments', len(segments), 'per fold', np.bincount(seg_fold).tolist())
    occ_all = occurrence_scores(data['routing']) > 0
    X = data['X']
    n_rows = len(X)
    S_cur = np.zeros((n_rows, KEYS), np.float16); S_next = np.zeros((n_rows, KEYS), np.float16)
    S_topic = np.zeros((n_rows, KEYS), np.float16) if args.version == 'v2' else None
    v2 = args.version == 'v2'
    prior = {}
    # (1) out-of-fold draft heads
    for f in range(args.folds):
        fit_segs = [s for s, k in zip(segments, seg_fold) if k != f]; hold_segs = [s for s, k in zip(segments, seg_fold) if k == f]
        now = np.concatenate([s[:-1] for s in fit_segs]); nxt = np.concatenate([s[1:] for s in fit_segs])
        rows_fit = np.concatenate(fit_segs)
        flat = X[rows_fit].reshape(len(rows_fit), -1).astype(np.float32)
        mean, std = flat.mean(0), flat.std(0) + 1e-6
        del flat
        xa = standardize(X[now], mean, std)
        # both heads from one eigendecomposition: stack the two label blocks
        ya = np.concatenate([occ_all[now].reshape(len(now), -1), occ_all[nxt].reshape(len(nxt), -1)], 1).astype(np.float32)
        weights, ybar = fit_ridge(xa, ya, [LAMBDA]); W = weights[LAMBDA]
        del xa, ya
        extra = {}
        if v2:       # request-topic head: EMA of the draft states so far -> share of the next passes that use each key
            fx, fy = [], []
            for sg in fit_segs:
                lab = horizon_labels(occ_all[sg].reshape(len(sg), -1)); ok = ~np.isnan(lab[:, 0])
                fx.append(ema_features(standardize(X[sg], mean, std))[ok]); fy.append(lab[ok])
            fx = np.concatenate(fx); fy = np.concatenate(fy)
            tw, tb = fit_ridge(fx, fy, [TOPIC_LAMBDA]); del fx, fy
            extra = dict(W_topic=tw[TOPIC_LAMBDA].astype(np.float32), ybar_topic=tb.astype(np.float32))
        np.savez(args.output / f'heads_fold{f}.npz', mean=mean, std=std, W=W.astype(np.float32), ybar=ybar.astype(np.float32), **extra)
        hold_rows = np.concatenate(hold_segs)
        if v2:
            for sg in hold_segs:
                S_topic[sg] = (ema_features(standardize(X[sg], mean, std)) @ extra['W_topic'] + extra['ybar_topic']).astype(np.float16)
        for i in range(0, len(hold_rows), 4096):
            ch = hold_rows[i:i + 4096]
            sc = standardize(X[ch], mean, std) @ W + ybar
            S_cur[ch] = sc[:, :KEYS]; S_next[ch] = sc[:, KEYS:]
        prior[f] = occ_all[now].reshape(len(now), -1).mean(0).astype(np.float32)
        log(f'fold {f}: heads fitted on {len(now)} passes, scored {len(hold_rows)} held-out passes')
    prior_all = np.mean([prior[f] for f in range(args.folds)], 0).astype(np.float32)
    np.save(args.output / 'prior_freq.npy', prior_all)
    # (2) tables
    rng = np.random.default_rng(args.seed + 7)
    tabs = {k: dict(Xa=[], ya=[], Xr=[], yr=[], fold=[]) for k in ('t',)}
    t = tabs['t']
    for si, seg in enumerate(segments):
        f = int(seg_fold[si]); hs = HistoryState(prior[f], args.version)
        occ = occ_all[seg].reshape(len(seg), -1)
        lab_a, lab_r = next_use_labels(occ)
        sc, sn = S_cur[seg].astype(np.float32), S_next[seg].astype(np.float32)
        st = S_topic[seg].astype(np.float32) if v2 else [None] * len(seg)
        idx_all = np.arange(KEYS)
        for ti in range(len(seg)):
            fa = hs.ahead(idx_all, sc[ti], sn[ti], st[ti])
            hs.update(idx_all, occ[ti].astype(np.float64))
            fr = hs.ran(idx_all, occ[ti].astype(np.float32), sn[ti], st[ti])
            recent = np.flatnonzero(fa[:, AHEAD_FEATURES.index('age')] <= 8)
            pick = np.concatenate([rng.choice(KEYS, args.keys_uniform, replace=False),
                                   rng.choice(recent, min(args.keys_recent, len(recent)), replace=False) if len(recent) else np.empty(0, int)])
            pick = np.unique(pick)
            keep_a = lab_a[ti, pick] >= 0; keep_r = lab_r[ti, pick] >= 0
            t['Xa'].append(fa[pick[keep_a]]); t['ya'].append(lab_a[ti, pick[keep_a]]); t['Xr'].append(fr[pick[keep_r]]); t['yr'].append(lab_r[ti, pick[keep_r]])
            t['fold'].append(np.full(keep_a.sum(), f, np.int8)); t.setdefault('fold_r', []).append(np.full(keep_r.sum(), f, np.int8))
            hs.end_pass()
        if si % 100 == 0:
            log(f'tables: segment {si}/{len(segments)}')
    Xa = np.concatenate(t['Xa']); ya = np.concatenate(t['ya']); fa_ = np.concatenate(t['fold'])
    Xr = np.concatenate(t['Xr']); yr = np.concatenate(t['yr']); fr_ = np.concatenate(t['fold_r'])
    log('rows ahead', len(ya), 'ran', len(yr), 'mean N', float(ya.mean()), float(yr.mean()))
    np.savez(args.output / 'tables.npz', Xa=Xa, ya=ya, fa=fa_, Xr=Xr, yr=yr, fr=fr_)
    log('saved tables')
    # (3) scorers: evaluate on fold 3 first, then refit on everything
    report = {}
    def fit(X_, y_):
        m = HistGradientBoostingRegressor(loss='poisson', max_iter=args.max_iter, learning_rate=0.1, max_leaf_nodes=63,
                                          min_samples_leaf=200, early_stopping=True, validation_fraction=0.05, random_state=args.seed)
        return m.fit(X_, y_)
    hold = args.holdout_fold
    names = (AHEAD_FEATURES_V2, RAN_FEATURES_V2) if v2 else (AHEAD_FEATURES, RAN_FEATURES)
    for name, X_, y_, f_, feats in (('ahead', Xa, ya, fa_, names[0]), ('ran', Xr, yr, fr_, names[1])):
        tr, te = f_ != hold, f_ == hold
        m = fit(X_[tr], y_[tr]); mu = m.predict(X_[te])
        r9 = X_[te][:, feats.index('r9')]; enu = 1.0 / r9 - 1.0
        report[name] = dict(holdout_deviance_model=poisson_deviance(y_[te], mu), holdout_deviance_enu_guess=poisson_deviance(y_[te], enu),
                            holdout_mean_label=float(y_[te].mean()), holdout_mean_pred=float(mu.mean()), iterations=int(m.n_iter_), rows=int(te.sum()))
        log(name, json.dumps(report[name]))
        final = fit(X_, y_)
        with open(args.output / f'{name}.pkl', 'wb') as fh:
            pickle.dump(final, fh)
        report[name]['final_iterations'] = int(final.n_iter_)
    (args.output / 'config.json').write_text(json.dumps(dict(
        dataset_sha256=sha256(args.dataset), seed=args.seed, folds=args.folds, segments=len(segments), lam=LAMBDA,
        version=args.version, holdout_fold=args.holdout_fold, features=dict(ahead=names[0], ran=names[1]), report=report, rows=dict(ahead=int(len(ya)), ran=int(len(yr)))), indent=1))
    log('Wrote', args.output)


if __name__ == '__main__':
    main()
