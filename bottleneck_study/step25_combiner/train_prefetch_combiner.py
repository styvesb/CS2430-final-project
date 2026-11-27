"""Offline (CPU): how well does the MLP head predict the experts that prefetch actually has to load?

Prefetch only matters for experts that are not on the GPU, and those are the ones not used recently. This script
scores the current-pass MLP head on exactly those experts, and fits a small combiner that adds the history the
scheduler already keeps:
  logit   the MLP head's score for the expert in this pass (from the pass's draft features)
  rate    the expert's decayed use rate before this pass (what the expected-next-use eviction rule tracks)
  prev    whether the expert was used in the previous pass
  combined = logistic regression on [logit, rate, prev], fitted on a sample of train passes
Evaluation is on the validation split, by how long ago the expert was last used ('gap' in passes; gap 1 = used in
the previous pass). For each group: how many experts a pass needs, and at several probability thresholds how many
the predictor would prefetch per pass, what fraction of those is needed (precision) and what fraction of the needed
ones it finds (recall).
usage: script DATASET.npz MLP_ARTIFACT.npz OUTDIR
"""
import json, sys, time
import numpy as np

path, mlp_path, out = sys.argv[1:4]
GAMMA, PRIOR, WEIGHT = 0.9, 16.3 / 128, 2.0
t0 = time.time()
with np.load(path, allow_pickle=False) as d:
    X = d['X']; Y = (d['Y'] > 0).reshape(len(d['Y']), -1)
    splits = d['splits']; requests = d['request_ids']; passes = d['pass_indices']
N, K = Y.shape; print('loaded', X.shape, Y.shape, round(time.time() - t0), 's', flush=True)
with np.load(mlp_path, allow_pickle=False) as d:
    w1, b1, w2, b2, mean, scale = (d[k].astype(np.float32) for k in ('w1', 'b1', 'w2', 'b2', 'mean', 'scale'))

rng = np.random.default_rng(2430)
keep = np.concatenate([rng.choice(np.flatnonzero(splits == 'train'), 3000, replace=False), np.flatnonzero(splits == 'validation'), np.flatnonzero(splits == 'test')])
slot = np.full(N, -1); slot[keep] = np.arange(len(keep))
rate = np.zeros((len(keep), K), np.float16); gap = np.zeros((len(keep), K), np.uint8)      # gap: passes since last use, 255 = never in this request
order = np.lexsort((passes, requests)); cnt = None; runs = 0.0; last = None; previous = None
for i in order:
    if previous is None or requests[i] != requests[previous] or passes[i] != passes[previous] + 1:
        cnt = np.zeros(K); runs = 0.0; last = np.full(K, 255, np.int64)
    if slot[i] >= 0:
        rate[slot[i]] = (cnt + WEIGHT * PRIOR) / (runs + WEIGHT); gap[slot[i]] = last
    cnt = GAMMA * cnt + Y[i]; runs = GAMMA * runs + 1
    last = np.where(Y[i], 1, np.minimum(last + 1, 255)); previous = i
print('history', round(time.time() - t0), 's', flush=True)

logit = np.zeros((len(keep), K), np.float16)
for a in range(0, len(keep), 1024):
    rows = keep[a:a + 1024]
    x = (X[rows].astype(np.float16).astype(np.float32).reshape(len(rows), -1) - mean) / scale       # the artifact's preprocessing
    logit[a:a + 1024] = np.maximum(x @ w1.T + b1, 0) @ w2.T + b2
del X
print('MLP scores', round(time.time() - t0), 's', flush=True)

sel = {s: np.flatnonzero(splits[keep] == s) for s in ('train', 'validation', 'test')}
def features(rows):
    return [logit[rows].astype(np.float32).reshape(-1), rate[rows].astype(np.float32).reshape(-1), (gap[rows] == 1).astype(np.float32).reshape(-1)]
def fit(columns, y):
    A = np.stack([np.ones(len(y), np.float32)] + columns, 1); w = np.zeros(A.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-(A @ w))); g = A.T @ (p - y) / len(y); H = (A * (p * (1 - p))[:, None]).T @ A / len(y)
        w -= np.linalg.solve(H + 1e-6 * np.eye(len(w)), g)
    return w
tr = sel['train']; ytr = Y[keep[tr]].reshape(-1).astype(np.float32); ftr = features(tr)
w_all = fit(ftr, ytr)
old = (gap[tr] != 1).reshape(-1)                                # fitted only on experts not used in the previous pass
w_old = fit([c[old] for c in ftr[:2]], ytr[old])
print('combiner [bias, logit, rate, prev], all experts:', np.round(w_all, 3), '| [bias, logit, rate], experts not used in the previous pass:', np.round(w_old, 3), flush=True)

result = dict(weights_all=w_all.tolist(), weights_not_previous=w_old.tolist(), gamma=GAMMA, groups={})
sigmoid = lambda z: 1 / (1 + np.exp(-z))
for split in ('validation', 'test'):
    rows = sel[split]; y = Y[keep[rows]]; g = gap[rows]; lg = logit[rows].astype(np.float32); rt = rate[rows].astype(np.float32)
    p_mlp = sigmoid(lg); p_comb = sigmoid(w_old[0] + w_old[1] * lg + w_old[2] * rt); p_rate = rt
    n = len(rows)
    print(f"\n== {split}: {n} passes, {y.sum() / n:.1f} needed experts per pass")
    for name, mask in (('gap 1 (used in previous pass)', g == 1), ('gap 2', g == 2), ('gap 3-4', (g >= 3) & (g <= 4)), ('gap 5-9', (g >= 5) & (g <= 9)),
                       ('gap 10+ or first use', g >= 10), ('gap >= 2 (all not used in previous pass)', g >= 2), ('gap >= 5', g >= 5)):
        need = y & mask; total = need.sum()
        print(f"  {name}: {mask.sum() / n:.0f} experts per pass in the group, {total / n:.1f} needed ({total / mask.sum():.3f})")
        entry = dict(experts_per_pass=float(mask.sum() / n), needed_per_pass=float(total / n), predictors={})
        for pname, p in (('MLP alone', p_mlp), ('MLP + use rate', p_comb), ('use rate alone', p_rate)):
            line = []; curve = []
            for threshold in (0.9, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05):
                chosen = mask & (p >= threshold); k = chosen.sum(); hit = (chosen & y).sum()
                line.append(f"{threshold:.2f}: {k / n:6.1f}/pass prec {hit / max(k, 1):.2f} rec {hit / max(total, 1):.2f}")
                curve.append(dict(threshold=threshold, prefetched_per_pass=float(k / n), precision=float(hit / max(k, 1)), recall=float(hit / max(total, 1))))
            print(f"      {pname:15s} " + ' | '.join(line))
            entry['predictors'][pname] = curve
        result['groups'][f'{split}|{name}'] = entry
np.savez(out + '/prefetch_combiner.npz', weights_all=w_all, weights_not_previous=w_old, gamma=GAMMA)
json.dump(result, open(out + '/prefetch_combiner.json', 'w'), indent=1)
print('done', round(time.time() - t0), 's')
