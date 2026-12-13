"""Next-pass expert-use head and history features for draft-informed eviction (CPU).

The head maps the draft states of pass r (4096 standardized features) to which experts the NEXT pass of the same
request uses (ridge, closed form). Training requests are split by topic family into A (fit the ridge) and B (fit the
logistic combiner and pick the ridge penalty), so the combiner never sees the head's in-sample scores. Validation and
test requests are never used here.

  .venv/bin/python -m baselines.policy.next_pass --output experiments/draft_evict_v1/next_head
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from baselines.spice.evaluate import DATASET, sha256
from baselines.spice.predictors import occurrence_scores
from dataset_utils import load_dataset, request_segments, split_masks

LAYERS, EXPERTS = 48, 128
USE_RATE_PRIOR, USE_RATE_PRIOR_WEIGHT, DECAY = 16.3 / 128, 2.0, 0.9      # as residency.scheduler
FEATURES = ('bias', 'next_score', 'used_now', 'rate', 'used_last')


def history_features(occ, segments, decay=DECAY):
    """Per pass, before it runs: decayed use rate and use in the previous pass of every key, as the ENU scheduler sees them.

    occ (n, 48, 128) bool union labels; segments lists of row indices (each starts cold). Returns rate, used_last (n, 6144) float32."""
    n = len(occ)
    rate = np.empty((n, LAYERS * EXPERTS), np.float32); last = np.zeros((n, LAYERS * EXPERTS), np.float32)
    flat = occ.reshape(n, -1).astype(np.float32)
    for segment in segments:
        count = np.zeros(LAYERS * EXPERTS, np.float32); runs = 0.0; previous = np.zeros(LAYERS * EXPERTS, np.float32)
        for row in segment:
            rate[row] = (count + USE_RATE_PRIOR_WEIGHT * USE_RATE_PRIOR) / (runs + USE_RATE_PRIOR_WEIGHT)
            last[row] = previous
            count = decay * count + flat[row]; runs = decay * runs + 1.0; previous = flat[row]
    return rate, last


def standardize(x, mean, std):
    return (x.reshape(len(x), -1).astype(np.float32) - mean) / std


def fit_ridge(xa, ya, penalties):
    """Closed-form ridge for several penalties from one eigendecomposition. xa standardized (n, d); ya (n, k) float."""
    xa_t = torch.from_numpy(xa); n = len(xa)
    ybar = ya.mean(0)
    gram = (xa_t.T @ xa_t).double() / n
    values, vectors = torch.linalg.eigh(gram)
    xty = (xa_t.T @ torch.from_numpy(ya - ybar)).double() / n
    rotated = vectors.T @ xty
    return {lam: (vectors @ (rotated / (values + lam)[:, None])).float().numpy() for lam in penalties}, ybar


def recall_at(scores, labels, k=16):
    """Mean over passes and layers of the share of used experts among the layer's top-k scores."""
    top = np.argpartition(-scores, k - 1, axis=-1)[..., :k]
    hit = np.take_along_axis(labels, top, axis=-1).sum(-1)
    total = labels.sum(-1)
    ok = total > 0
    return float((hit[ok] / total[ok]).mean())


def combiner_rows(s_next, used_now, rate, used_last):
    return np.stack([np.ones_like(s_next), s_next, used_now, rate, used_last], -1)


def fit_logistic(x, y, columns, steps=60):
    """Logistic regression restricted to `columns` of x (others get weight 0). Returns weights (5,)."""
    xt = torch.from_numpy(x[:, columns].astype(np.float32)); yt = torch.from_numpy(y.astype(np.float32))
    w = torch.zeros(len(columns), requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1.0, max_iter=steps, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(); loss = torch.nn.functional.binary_cross_entropy_with_logits(xt @ w, yt); loss.backward(); return loss
    opt.step(closure)
    full = np.zeros(x.shape[1]); full[columns] = w.detach().numpy()
    return full


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=Path, default=Path(DATASET)); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--b-share', type=float, default=0.2); p.add_argument('--seed', type=int, default=2430)
    p.add_argument('--combiner-pairs', type=int, default=1500)
    p.add_argument('--penalties', default='0.3,1,3,10,30,100,1000')
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f'Refusing to overwrite {args.output}')
    data = load_dataset(args.dataset)
    train, _ = split_masks(data, 'validation')
    segments = [s for s in request_segments(data, train) if len(s) > 1]
    fam = data['topic_families']
    families = sorted({fam[s[0]] for s in segments})
    rng = np.random.default_rng(args.seed); order = rng.permutation(len(families))
    b_fam = {families[i] for i in order[:max(1, int(len(families) * args.b_share))]}
    seg_a = [s for s in segments if fam[s[0]] not in b_fam]; seg_b = [s for s in segments if fam[s[0]] in b_fam]
    print(f'train segments {len(segments)}: A {len(seg_a)} B {len(seg_b)}  (B families {len(b_fam)} of {len(families)})', flush=True)
    occ = occurrence_scores(data['routing']) > 0            # (n, 48, 128) bool, all rows
    X = data['X']

    def pairs(segs):
        a = np.concatenate([s[:-1] for s in segs]); b = np.concatenate([s[1:] for s in segs]); return a, b
    a_now, a_next = pairs(seg_a); b_now, b_next = pairs(seg_b)
    rows_a = np.concatenate(seg_a)
    mean = X[rows_a].reshape(len(rows_a), -1).astype(np.float32).mean(0)
    std = X[rows_a].reshape(len(rows_a), -1).astype(np.float32).std(0) + 1e-6
    xa = standardize(X[a_now], mean, std); ya = occ[a_next].reshape(len(a_next), -1).astype(np.float32)
    penalties = [float(x) for x in args.penalties.split(',')]
    print('fitting ridge on', xa.shape, flush=True)
    weights, ybar = fit_ridge(xa, ya, penalties)
    xb = standardize(X[b_now], mean, std); yb = occ[b_next]
    report = {}
    for lam, w in weights.items():
        s = (xb @ w + ybar).reshape(-1, LAYERS, EXPERTS)
        report[lam] = recall_at(s, yb)
        print(f'penalty {lam}: recall@16 on B {report[lam]:.4f}', flush=True)
    best = max(report, key=report.get); w = weights[best]
    # reference: recall@16 of the decayed use rate alone on B
    rate, last = history_features(occ, seg_b)
    print(f'rate-only recall@16 on B {recall_at(rate[b_now].reshape(-1, LAYERS, EXPERTS), yb):.4f}; '
          f'used-this-pass recall@16 {recall_at(occ[b_now].astype(np.float32), yb):.4f}', flush=True)
    # combiner: features for a layer that has just run (used_now known), label = used in the next pass
    pick = np.random.default_rng(args.seed + 1).choice(len(b_now), size=min(args.combiner_pairs, len(b_now)), replace=False)
    s_next = (xb[pick] @ w + ybar).astype(np.float32)
    xs = combiner_rows(s_next, occ[b_now[pick]].reshape(len(pick), -1).astype(np.float32), rate[b_now[pick]], last[b_now[pick]])
    xs = xs.reshape(-1, 5); ys = yb[pick].reshape(-1)
    combos = {'history_only': [0, 2, 3, 4], 'next_head': [0, 1, 2, 3, 4], 'next_head_only': [0, 1]}
    comb = {}
    for name, cols in combos.items():
        wc = fit_logistic(xs, ys, cols); comb[name] = wc.tolist()
        z = xs @ wc; ll = float(np.mean(np.logaddexp(0, z) - ys * z))
        print(f'combiner {name}: weights {np.round(wc, 3).tolist()} logloss {ll:.5f}', flush=True)
    args.output.mkdir(parents=True)
    np.savez(args.output / 'next_head.npz', mean=mean, std=std, W=w.astype(np.float32), ybar=ybar.astype(np.float32))
    (args.output / 'combiners.json').write_text(json.dumps(dict(features=FEATURES, weights=comb)))
    (args.output / 'config.json').write_text(json.dumps(dict(
        dataset_sha256=sha256(args.dataset), seed=args.seed, penalty=best, penalty_recall_at_16_on_B=report,
        train_segments=len(segments), A=len(seg_a), B=len(seg_b), b_families=sorted(b_fam), pairs_A=len(a_now), pairs_B=len(b_now),
        combiner_pairs=int(len(pick))), default=str, indent=1))
    print('Wrote', args.output)


if __name__ == '__main__':
    main()
