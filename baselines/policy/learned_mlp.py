"""Distil the learned time-to-next-use scorers into small MLPs that evaluate in microseconds (CPU, torch for training only).

The gradient-boosted scorers cost tens of milliseconds of host time per pass; a live scheduler cannot afford that. This trains a
2-hidden-layer Poisson MLP on the saved training tables (same rows, same hold-out fold) and exports plain numpy weights.

  .venv/bin/python -m baselines.policy.learned_mlp --tables experiments/draft_evict_v1/learned_v2 --output experiments/draft_evict_v1/learned_v2_mlp
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch


class NumpyMLP:
    """Feed-forward scorer with `.predict(X) -> expected idle passes`, numpy only."""

    cols = None          # models pickled before the column selection existed use every feature

    def __init__(self, mean, std, weights, biases, cols=None):
        self.mean, self.std, self.weights, self.biases, self.cols = mean, std, weights, biases, cols

    def predict(self, X):
        X = np.asarray(X, np.float32)
        h = ((X if self.cols is None else X[:, self.cols]) - self.mean) / self.std
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ w + b
            if i < len(self.weights) - 1:
                h = h * (1.0 / (1.0 + np.exp(-h)))          # SiLU
        return np.exp(np.clip(h[:, 0], -10, 5))


class NumpyDistMLP(NumpyMLP):
    """Softmax over N = 0..CAP idle passes. predict() returns E[min(N, horizon)] (the full mean when horizon is None):
    the idle time that matters is bounded by how long a slot would be kept anyway."""

    def __init__(self, mean, std, weights, biases, horizon=None, cols=None):
        super().__init__(mean, std, weights, biases, cols); self.horizon = horizon

    def proba(self, X):
        X = np.asarray(X, np.float32)
        h = ((X if self.cols is None else X[:, self.cols]) - self.mean) / self.std
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ w + b
            if i < len(self.weights) - 1:
                h = h * (1.0 / (1.0 + np.exp(-h)))
        h = h - h.max(1, keepdims=True); e = np.exp(h)
        return e / e.sum(1, keepdims=True)

    def predict_with_p0(self, X):
        """(expected truncated idle passes, P(N = 0)) from one forward pass."""
        p = self.proba(X)
        survive = 1.0 - np.cumsum(p, 1)
        k = survive.shape[1] if self.horizon is None else min(self.horizon, survive.shape[1])
        return survive[:, :k].sum(1), p[:, 0]

    def predict(self, X):
        p = self.proba(X)
        survive = 1.0 - np.cumsum(p, 1)                 # P(N > k) for k = 0..CAP
        k = survive.shape[1] if self.horizon is None else min(self.horizon, survive.shape[1])
        return survive[:, :k].sum(1)


def fit(X, y, hidden, epochs, batch, lr, threads, seed, classes=0):
    torch.manual_seed(seed); torch.set_num_threads(threads)
    mean, std = X.mean(0), X.std(0) + 1e-6
    Xt = torch.from_numpy((X - mean) / std); yt = torch.from_numpy(y.astype(np.float32))
    layers, d = [], X.shape[1]
    for h in hidden:
        layers += [torch.nn.Linear(d, h), torch.nn.SiLU()]; d = h
    layers.append(torch.nn.Linear(d, classes or 1))
    net = torch.nn.Sequential(*layers)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    steps = epochs * (len(Xt) // batch); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    loss_fn = torch.nn.PoissonNLLLoss(log_input=True) if not classes else None
    yt_long = torch.from_numpy(y.astype(np.int64)) if classes else None
    step = 0
    for ep in range(epochs):
        perm = torch.randperm(len(Xt)); total = 0.0
        for i in range(0, len(Xt) - batch + 1, batch):
            ix = perm[i:i + batch]
            out = net(Xt[ix])
            loss = loss_fn(out[:, 0], yt[ix]) if not classes else torch.nn.functional.cross_entropy(out, yt_long[ix]); opt.zero_grad(); loss.backward(); opt.step(); sched.step(); total += float(loss); step += 1
        print(f'  epoch {ep}: train poisson nll {total / (len(Xt) // batch):.4f}', flush=True)
    W = [m.weight.detach().numpy().T.copy() for m in net if isinstance(m, torch.nn.Linear)]
    B = [m.bias.detach().numpy().copy() for m in net if isinstance(m, torch.nn.Linear)]
    cls = NumpyDistMLP if classes else NumpyMLP
    return cls(mean.astype(np.float32), std.astype(np.float32), W, B)


def with_cols(model, cols):
    model.cols = cols
    return model


def main(argv=None):
    from .learned_train import poisson_deviance
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tables', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--hidden', default='64,64'); p.add_argument('--epochs', type=int, default=6); p.add_argument('--batch', type=int, default=4096)
    p.add_argument('--v1-columns', action='store_true', help='train on the v1 feature columns only (the first 11 AHEAD / 10 RAN columns)')
    p.add_argument('--no-draft', action='store_true', help='control: drop the draft-score features (s_cur, s_next) from the v1 columns')
    p.add_argument('--distribution', action='store_true', help='softmax over N=0..16 instead of a Poisson mean')
    p.add_argument('--lr', type=float, default=3e-3); p.add_argument('--threads', type=int, default=8); p.add_argument('--seed', type=int, default=2430)
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f'Refusing to overwrite {args.output}')
    cfg = json.loads((args.tables / 'config.json').read_text()); hold = cfg['holdout_fold']
    t = np.load(args.tables / 'tables.npz')
    hidden = [int(x) for x in args.hidden.split(',')]
    args.output.mkdir(parents=True); report = {}
    ca, cr = (11, 10) if args.v1_columns or args.no_draft else (t['Xa'].shape[1], t['Xr'].shape[1])
    keep = dict(ahead=list(range(9)), ran=list(range(9))) if args.no_draft else {}      # v1 columns 0-8 are history only
    for name, X, y, f in (('ahead', t['Xa'][:, :ca], t['ya'], t['fa']), ('ran', t['Xr'][:, :cr], t['yr'], t['fr'])):
        if name in keep:
            X = X[:, keep[name]]
        t0 = time.time()
        tr, te = f != hold, f == hold
        classes = 17 if args.distribution else 0
        m = fit(X[tr], y[tr], hidden, args.epochs, args.batch, args.lr, args.threads, args.seed, classes)
        mu = m.predict(X[te])
        report[name] = dict(holdout_deviance_mlp=poisson_deviance(y[te], mu), holdout_mean_pred=float(mu.mean()), holdout_mean_label=float(y[te].mean()), rows=int(te.sum()))
        print(name, json.dumps(report[name]), f'{time.time() - t0:.0f}s', flush=True)
        final = fit(X, y, hidden, args.epochs, args.batch, args.lr, args.threads, args.seed, classes)
        if name in keep:
            final.cols = keep[name]          # the scheduler passes the full v1 feature matrix
        pickle.dump(final, open(args.output / f'{name}.pkl', 'wb'))
    for k in ('prior_freq.npy',):
        (args.output / k).write_bytes((args.tables / k).read_bytes())
    for k in range(cfg['folds']):
        (args.output / f'heads_fold{k}.npz').write_bytes((args.tables / f'heads_fold{k}.npz').read_bytes())
    (args.output / 'config.json').write_text(json.dumps(dict(cfg, **(dict(version='v1') if args.v1_columns or args.no_draft else {}), distilled_from=str(args.tables), hidden=hidden, epochs=args.epochs, mlp_report=report, distribution=args.distribution), indent=1))
    print('Wrote', args.output)


if __name__ == '__main__':
    main()
