"""End-to-end draft-conditioned idle-time scorer ("two tower"), CPU.

The boosted/MLP scorers see the draft only through two linear ridge scores per key. Here the draft state of the pass is encoded by
a small network into a vector z, every (layer, expert) key has a learned embedding, and their dot product joins the per-key
history features in a small MLP that outputs the distribution of idle passes N (0..16, as in learned_evict). Training rows come
from training requests only; evaluation uses the same hold-out topic-family fold as the other scorers.

  .venv/bin/python -m baselines.policy.twotower --output experiments/draft_evict_v1/twotower
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from baselines.spice.evaluate import DATASET, sha256
from baselines.spice.predictors import occurrence_scores
from dataset_utils import load_dataset, request_segments, split_masks

from .learned_evict import AHEAD_FEATURES_V2, KEYS, RAN_FEATURES_V2, HistoryState, next_use_labels
from .learned_train import poisson_deviance

AHEAD_DROP = ('s_cur', 's_next', 's_topic'); RAN_DROP = ('s_next', 's_topic')
AHEAD_COLS = [i for i, n in enumerate(AHEAD_FEATURES_V2) if n not in AHEAD_DROP]
RAN_COLS = [i for i, n in enumerate(RAN_FEATURES_V2) if n not in RAN_DROP]
CLASSES = 17


def silu(h):
    return h * (1.0 / (1.0 + np.exp(-h)))


class NumpyTower:
    """Inference twin of Net. `set_draft(x)` once per pass (x: raw 4096 draft features), then `predict(feats, idx)`."""

    def __init__(self, state, cols, mean_x, std_x, mean_h, std_h, horizon=None):
        self.p = {k: np.asarray(v, np.float32) for k, v in state.items()}
        self.cols, self.mean_x, self.std_x, self.mean_h, self.std_h, self.horizon = cols, mean_x, std_x, mean_h, std_h, horizon
        self.needs_keys = True; self.z = None

    def set_draft(self, x):
        h = (np.asarray(x, np.float32).reshape(-1) - self.mean_x) / self.std_x
        h = silu(h @ self.p['t1w'] + self.p['t1b'])
        self.z = h @ self.p['t2w'] + self.p['t2b']

    def predict(self, feats, idx):
        h = (feats[:, self.cols] - self.mean_h) / self.std_h
        hh = silu(h @ self.p['h1w'] + self.p['h1b'])
        s = (self.p['emb'][idx] @ self.z + self.p['kb'][idx])[:, None]
        g = silu(np.concatenate([hh, s, self.p['emb'][idx] * self.z], 1) @ self.p['o1w'] + self.p['o1b'])
        out = g @ self.p['o2w'] + self.p['o2b']
        out = out - out.max(1, keepdims=True); e = np.exp(out); pr = e / e.sum(1, keepdims=True)
        survive = 1.0 - np.cumsum(pr, 1)
        k = survive.shape[1] if self.horizon is None else min(self.horizon, survive.shape[1])
        return survive[:, :k].sum(1)


class Net(torch.nn.Module):
    def __init__(self, n_hist, d=48, hidden=128):
        super().__init__()
        self.t1 = torch.nn.Linear(4096, 256); self.t2 = torch.nn.Linear(256, d)
        self.emb = torch.nn.Parameter(torch.randn(KEYS, d) * 0.05); self.kb = torch.nn.Parameter(torch.zeros(KEYS))
        self.h1 = torch.nn.Linear(n_hist, hidden)
        self.o1 = torch.nn.Linear(hidden + 1 + d, hidden); self.o2 = torch.nn.Linear(hidden, CLASSES)

    def encode(self, x):
        return self.t2(torch.nn.functional.silu(self.t1(x)))

    def forward(self, z_rows, key, hist):
        e = self.emb[key]
        hh = torch.nn.functional.silu(self.h1(hist))
        s = ((e * z_rows).sum(1) + self.kb[key])[:, None]
        g = torch.nn.functional.silu(self.o1(torch.cat([hh, s, e * z_rows], 1)))
        return self.o2(g)

    def export(self):
        w = lambda m: m.weight.detach().numpy().T.copy(); b = lambda m: m.bias.detach().numpy().copy()
        return dict(t1w=w(self.t1), t1b=b(self.t1), t2w=w(self.t2), t2b=b(self.t2), emb=self.emb.detach().numpy().copy(), kb=self.kb.detach().numpy().copy(),
                    h1w=w(self.h1), h1b=b(self.h1), o1w=w(self.o1), o1b=b(self.o1), o2w=w(self.o2), o2b=b(self.o2))


def build(args, data, segments, seg_fold, occ_all, log):
    """Per training pass, sampled keys with history features, key id and labels (AHEAD and RAN)."""
    rng = np.random.default_rng(args.seed + 11)
    prior = {}
    for f in range(args.folds):
        rows = np.concatenate([s for s, k in zip(segments, seg_fold) if k != f])
        prior[f] = occ_all[rows].reshape(len(rows), -1).mean(0).astype(np.float32)
    out = {k: [] for k in ('row', 'fold', 'Ha', 'ka', 'ya', 'na', 'Hr', 'kr', 'yr', 'nr')}
    zero = np.zeros(KEYS, np.float32); idx_all = np.arange(KEYS)
    for si, seg in enumerate(segments):
        f = int(seg_fold[si]); hs = HistoryState(prior[f], 'v2')
        occ = occ_all[seg].reshape(len(seg), -1); lab_a, lab_r = next_use_labels(occ)
        for ti in range(len(seg)):
            fa = hs.ahead(idx_all, zero, zero, zero)
            hs.update(idx_all, occ[ti].astype(np.float64)); fr = hs.ran(idx_all, occ[ti].astype(np.float32), zero, zero)
            recent = np.flatnonzero(fa[:, AHEAD_FEATURES_V2.index('age')] <= 8)
            pick = np.unique(np.concatenate([rng.choice(KEYS, args.keys_uniform, replace=False),
                                             rng.choice(recent, min(args.keys_recent, len(recent)), replace=False) if len(recent) else np.empty(0, int)]))
            ka, kr = pick[lab_a[ti, pick] >= 0], pick[lab_r[ti, pick] >= 0]
            out['row'].append(seg[ti]); out['fold'].append(f)
            out['Ha'].append(fa[ka][:, AHEAD_COLS]); out['ka'].append(ka.astype(np.int16)); out['ya'].append(lab_a[ti, ka]); out['na'].append(len(ka))
            out['Hr'].append(fr[kr][:, RAN_COLS]); out['kr'].append(kr.astype(np.int16)); out['yr'].append(lab_r[ti, kr]); out['nr'].append(len(kr))
            hs.end_pass()
        if si % 200 == 0:
            log(f'tables: segment {si}/{len(segments)}')
    return {k: (np.concatenate(v) if k in ('Ha', 'ka', 'ya', 'Hr', 'kr', 'yr') else np.asarray(v)) for k, v in out.items()}


def train_one(args, X, mean_x, std_x, T, which, hold, log, threads):
    H, key, y, n = T['H' + which], T['k' + which], T['y' + which], T['n' + which]
    rows, fold = T['row'], T['fold']
    off = np.concatenate([[0], np.cumsum(n)])
    mean_h, std_h = H.mean(0), H.std(0) + 1e-6
    torch.manual_seed(args.seed); torch.set_num_threads(threads)
    net = Net(H.shape[1])
    Ht = torch.from_numpy((H - mean_h) / std_h); kt = torch.from_numpy(key.astype(np.int64)); yt = torch.from_numpy(y.astype(np.int64))
    def batch(pass_ids):
        sel = np.concatenate([np.arange(off[i], off[i + 1]) for i in pass_ids]); cnt = n[pass_ids]
        x = torch.from_numpy((X[rows[pass_ids]].reshape(len(pass_ids), -1).astype(np.float32) - mean_x) / std_x)
        z = net.encode(x)
        return torch.repeat_interleave(z, torch.from_numpy(cnt.astype(np.int64)), 0), sel
    train_ids = np.flatnonzero(fold != hold) if hold >= 0 else np.arange(len(fold)); test_ids = np.flatnonzero(fold == hold) if hold >= 0 else np.empty(0, int)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-5)
    bs = args.pass_batch; steps = args.epochs * (len(train_ids) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    rng = np.random.default_rng(args.seed)
    for ep in range(args.epochs):
        perm = rng.permutation(train_ids); tot = 0.0; nb = 0
        for i in range(0, len(perm) - bs + 1, bs):
            ids = perm[i:i + bs]; zr, sel = batch(ids)
            loss = torch.nn.functional.cross_entropy(net(zr, kt[sel], Ht[sel]), yt[sel])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += float(loss); nb += 1
        log(f'{which}: epoch {ep} train ce {tot / nb:.4f}')
    net.eval(); mus, ys = [], []
    if not len(test_ids):
        return NumpyTower(net.export(), AHEAD_COLS if which == 'a' else RAN_COLS, mean_x, std_x, mean_h.astype(np.float32), std_h.astype(np.float32)), {}
    with torch.no_grad():
        for i in range(0, len(test_ids), 128):
            ids = test_ids[i:i + 128]; zr, sel = batch(ids)
            p = torch.softmax(net(zr, kt[sel], Ht[sel]), 1).numpy(); mus.append(((1 - np.cumsum(p, 1)).sum(1))); ys.append(y[sel])
    mu, yy = np.concatenate(mus), np.concatenate(ys)
    rep = dict(holdout_deviance=poisson_deviance(yy, mu), holdout_mean_pred=float(mu.mean()), holdout_mean_label=float(yy.mean()), rows=int(len(yy)))
    log(which, json.dumps(rep))
    return NumpyTower(net.export(), AHEAD_COLS if which == 'a' else RAN_COLS, mean_x, std_x, mean_h.astype(np.float32), std_h.astype(np.float32)), rep


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=Path, default=Path(DATASET)); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--folds', type=int, default=4); p.add_argument('--seed', type=int, default=2430); p.add_argument('--holdout-fold', type=int, default=2)
    p.add_argument('--keys-uniform', type=int, default=40); p.add_argument('--keys-recent', type=int, default=40)
    p.add_argument('--epochs', type=int, default=4); p.add_argument('--pass-batch', type=int, default=48); p.add_argument('--threads', type=int, default=12)
    p.add_argument('--limit-segments', type=int, default=0); p.add_argument('--final-only', action='store_true', help='skip the hold-out fit (not used by default)')
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f'Refusing to overwrite {args.output}')
    args.output.mkdir(parents=True)
    t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:6.0f}s]', *a, flush=True)
    data = load_dataset(args.dataset); train, _ = split_masks(data, 'validation')
    segments = [np.asarray(s) for s in request_segments(data, train) if len(s) > 2]
    if args.limit_segments:
        segments = segments[::max(1, len(segments) // args.limit_segments)]
    fam = data['topic_families']; families = sorted({fam[s[0]] for s in segments})
    order = np.random.default_rng(args.seed).permutation(len(families))
    fold_of_family = {families[i]: k % args.folds for k, i in enumerate(order)}
    seg_fold = np.array([fold_of_family[fam[s[0]]] for s in segments])
    occ_all = occurrence_scores(data['routing']) > 0
    X = data['X']; rows_all = np.concatenate(segments)
    flat = X[rows_all].reshape(len(rows_all), -1).astype(np.float32); mean_x, std_x = flat.mean(0), flat.std(0) + 1e-6; del flat
    T = build(args, data, segments, seg_fold, occ_all, log)
    log('rows ahead', len(T['ya']), 'ran', len(T['yr']))
    report = {}; models = {}
    for which, name in (('a', 'ahead'), ('r', 'ran')):
        m, rep = train_one(args, X, mean_x, std_x, T, which, args.holdout_fold, log, args.threads)
        report[name] = rep; models[name] = m
        pickle.dump(m, open(args.output / f'{name}.pkl', 'wb'))
    (args.output / 'config.json').write_text(json.dumps(dict(
        version='tower', dataset_sha256=sha256(args.dataset), seed=args.seed, folds=args.folds, holdout_fold=args.holdout_fold, report=report,
        note='trained on the hold-out-excluded folds only (no refit on all folds); serving uses no ridge heads'), indent=1))
    log('Wrote', args.output)


if __name__ == '__main__':
    main()
