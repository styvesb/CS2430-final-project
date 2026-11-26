"""Offline (CPU, laptop): can anything available during pass n predict expert demand in pass n+1?

Eviction needs to know which resident experts will be used in the *next* pass (see step7 horizon
simulation). This script fits predictors of next-pass demand on the train split and scores them on
validation. All inputs are causal for the experts of a layer that has already run in pass n:
  rate      decayed use rate up to and including pass n (what the expected-next-use rule uses)
  now       whether the expert was used in pass n
  draft     ridge regression from the pass-n draft features to pass-(n+1) demand ("next-pass head")
  combined  logistic regression on [draft score, now, rate, previous-pass use]
Outputs next_pass_scores.npz with, for validation and test passes, the combined model's probability
of use in pass n+1 given used / not used in pass n (float16), for the eviction simulator.
usage: script DATASET.npz OUTDIR"""
import json, os, sys, time
import numpy as np
path, out = sys.argv[1], sys.argv[2]
NO_DRAFT = os.environ.get('ABLATE') == 'nodraft'      # ablation: history terms only, draft score removed
TAG = '_nodraft' if NO_DRAFT else ''
GAMMA, ALPHAS = 0.9, (1e3, 1e4, 1e5)
t0 = time.time()
with np.load(path, allow_pickle=False) as d:
    X = d['X'].astype(np.float32).reshape(len(d['X']), -1); Y = (d['Y'] > 0).reshape(len(d['Y']), -1)
    splits = d['splits']; prompts = d['prompt_ids']; requests = d['request_ids']; passes = d['pass_indices']
N, K = Y.shape; print('loaded', X.shape, Y.shape, round(time.time() - t0), 's', flush=True)

# consecutive passes of the same request; decayed use rate and previous-pass use per pass
order = np.lexsort((passes, requests)); nxt = np.full(N, -1); prev = np.full(N, -1)
same = (requests[order][1:] == requests[order][:-1]) & (passes[order][1:] == passes[order][:-1] + 1)
nxt[order[:-1][same]] = order[1:][same]; prev[order[1:][same]] = order[:-1][same]
rate = np.zeros((N, K), np.float16)                      # before pass n (causal for every layer of pass n)
rate_after = np.zeros((N, K), np.float16)                # including pass n (what the eviction rule knows once a layer has run)
cnt = None; runs = 0.0
for pos, i in enumerate(order):
    if prev[i] < 0: cnt = np.zeros(K); runs = 0.0
    rate[i] = (cnt + 2.0 * 16.3 / 128) / (runs + 2.0)
    cnt = GAMMA * cnt + Y[i]; runs = GAMMA * runs + 1
    rate_after[i] = (cnt + 2.0 * 16.3 / 128) / (runs + 2.0)
has = nxt >= 0
idx = {s: np.flatnonzero(has & (splits == s)) for s in ('train', 'validation', 'test')}
print({s: len(v) for s, v in idx.items()}, 'pass pairs; mean demand per pass', Y.sum(1).mean(), flush=True)

# next-pass ridge head: standardised draft features of pass n -> demand of pass n+1
tr = idx['train']; mean = X[tr].mean(0); std = X[tr].std(0) + 1e-6
Z = lambda rows: (X[rows] - mean) / std
Ztr = Z(tr); Ytr = Y[nxt[tr]].astype(np.float32); ybar = Ytr.mean(0)
G = Ztr.T @ Ztr; B = Ztr.T @ (Ytr - ybar); del Ytr
print('normal equations', round(time.time() - t0), 's', flush=True)
va = idx['validation']; Zva = Z(va); Yva_next = Y[nxt[va]]
def recall_at(scores, truth, k=16):                      # per layer: fraction of used experts inside the top k
    s = scores.reshape(len(scores), 48, 128); t = truth.reshape(len(truth), 48, 128)
    top = np.argpartition(-s, k, axis=2)[:, :, :k]
    return float(np.take_along_axis(t, top, axis=2).sum() / t.sum())
best = None
for alpha in ALPHAS:
    W = np.linalg.solve(G + alpha * np.eye(G.shape[0], dtype=np.float32), B)
    r = recall_at(Zva @ W + ybar, Yva_next)
    print(f'ridge alpha {alpha:g}: validation recall@16 of next-pass demand {r:.4f}', flush=True)
    if best is None or r > best[0]: best = (r, alpha, W)
_, alpha, W = best; del G, B
draft = lambda rows: np.zeros((len(rows), K), np.float32) if NO_DRAFT else (Z(rows) @ W + ybar).astype(np.float32)

res = {'ridge_alpha': alpha}
sva = draft(va)
for name, s in (('rate', rate_after[va].astype(np.float32)), ('now', Y[va].astype(np.float32) + 1e-3 * rate_after[va]), ('draft', sva),
                ('prev', Y[prev[va]].astype(np.float32) * (prev[va] >= 0)[:, None])):
    res['recall@16 ' + name] = recall_at(s, Yva_next); res['recall@8 ' + name] = recall_at(s, Yva_next, 8)

# combiner: logistic regression on per-expert features, fitted on a sample of train pairs
def feats(rows):
    p = prev[rows]; yp = np.where((p >= 0)[:, None], Y[np.maximum(p, 0)], False)
    return draft(rows), Y[rows].astype(np.float32), rate[rows].astype(np.float32), yp.astype(np.float32)
rng = np.random.default_rng(2430); sample = rng.choice(tr, 3000, replace=False)
f = feats(sample); A = np.stack([np.ones(f[0].size, np.float32)] + [x.reshape(-1) for x in f], 1); y = Y[nxt[sample]].reshape(-1).astype(np.float32)
w = np.zeros(A.shape[1])
for it in range(30):                                     # Newton iterations
    p = 1 / (1 + np.exp(-(A @ w))); g = A.T @ (p - y) / len(y); H = (A * (p * (1 - p))[:, None]).T @ A / len(y)
    w -= np.linalg.solve(H + 1e-6 * np.eye(len(w)), g)
print('combiner weights [bias, draft, now, rate, prev]:', np.round(w, 3), flush=True)
def combine(f, now=None):
    d_, n_, r_, p_ = f
    if now is not None: n_ = np.full_like(n_, now)
    return 1 / (1 + np.exp(-(w[0] + w[1] * d_ + w[2] * n_ + w[3] * r_ + w[4] * p_)))
fva = feats(va); pc = combine(fva)
res['recall@16 combined'] = recall_at(pc, Yva_next); res['recall@8 combined'] = recall_at(pc, Yva_next, 8)
ll = lambda p, t: float(-(np.log(np.clip(p, 1e-6, 1)) * t + np.log(np.clip(1 - p, 1e-6, 1)) * (1 - t)).mean())
res['logloss combined'] = ll(pc, Yva_next); res['logloss rate'] = ll(rate_after[va].astype(np.float32), Yva_next); res['base rate'] = float(Yva_next.mean())
# oracle upper bound for recall is 1; "now" split: how much of next-pass demand is carried over from this pass
res['fraction of next-pass demand also used now'] = float((Yva_next & Y[va]).sum() / Yva_next.sum())
res['P(used next | used now)'] = float((Yva_next & Y[va]).sum() / Y[va].sum()); res['P(used next | not used now)'] = float((Yva_next & ~Y[va]).sum() / (~Y[va]).sum())
print(json.dumps(res, indent=1), flush=True)

keep = np.flatnonzero((splits == 'validation') | (splits == 'test'))
q1 = np.zeros((len(keep), K), np.float16); q0 = np.zeros((len(keep), K), np.float16)
for a in range(0, len(keep), 512):
    rows = keep[a:a + 512]; f = feats(rows)
    q1[a:a + 512] = combine(f, 1.0); q0[a:a + 512] = combine(f, 0.0)
draft_va = None
if not NO_DRAFT:                                         # ridge head itself, for a runtime prototype and its checks
    np.savez(out + '/next_pass_head.npz', mean=mean.astype(np.float32), std=std.astype(np.float32), W=W.astype(np.float32), ybar=ybar.astype(np.float32),
             combiner=w, gamma=GAMMA, alpha=alpha)
np.savez(out + f'/next_pass_scores{TAG}.npz', q_used=q1, q_unused=q0, prompt_ids=prompts[keep], splits=splits[keep], pass_indices=passes[keep], request_ids=requests[keep])
json.dump(dict(res, combiner_weights=w.tolist(), gamma=GAMMA, pairs={s: int(len(v)) for s, v in idx.items()}), open(out + f'/next_pass_predictability{TAG}.json', 'w'), indent=1)
print('done', round(time.time() - t0), 's')
