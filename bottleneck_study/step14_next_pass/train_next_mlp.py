"""Offline (CPU, numpy only): does a small MLP predict next-pass expert demand better than the ridge head?
4096 standardised draft features of pass n -> HIDDEN ReLU -> 6144 logits for demand in pass n+1,
binary cross-entropy, Adam. Reports validation recall@16 per epoch (ridge reference: 0.584).
usage: script DATASET.npz OUTDIR [HIDDEN] [EPOCHS]"""
import json, sys, time
import numpy as np
path, out = sys.argv[1], sys.argv[2]; HIDDEN = int(sys.argv[3]) if len(sys.argv) > 3 else 512; EPOCHS = int(sys.argv[4]) if len(sys.argv) > 4 else 12
rng = np.random.default_rng(2430); t0 = time.time()
with np.load(path, allow_pickle=False) as d:
    X = d['X'].astype(np.float32).reshape(len(d['X']), -1); Y = (d['Y'] > 0).reshape(len(d['Y']), -1)
    splits = d['splits']; requests = d['request_ids']; passes = d['pass_indices']
N, K = Y.shape
order = np.lexsort((passes, requests)); nxt = np.full(N, -1)
same = (requests[order][1:] == requests[order][:-1]) & (passes[order][1:] == passes[order][:-1] + 1)
nxt[order[:-1][same]] = order[1:][same]
tr = np.flatnonzero((nxt >= 0) & (splits == 'train')); va = np.flatnonzero((nxt >= 0) & (splits == 'validation'))
mean = X[tr].mean(0); std = X[tr].std(0) + 1e-6
Zva = (X[va] - mean) / std; Yva = Y[nxt[va]]
base = Y[nxt[tr[:20000]]].mean(0).clip(1e-3, 1 - 1e-3)
W1 = (rng.standard_normal((4096, HIDDEN)) * np.sqrt(2 / 4096)).astype(np.float32); b1 = np.zeros(HIDDEN, np.float32)
W2 = (rng.standard_normal((HIDDEN, K)) * np.sqrt(1 / HIDDEN) * 0.1).astype(np.float32); b2 = np.log(base / (1 - base)).astype(np.float32)
params = [W1, b1, W2, b2]; m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
def recall_at(scores, truth, k=16):
    s = scores.reshape(len(scores), 48, 128); t = truth.reshape(len(truth), 48, 128)
    top = np.argpartition(-s, k, axis=2)[:, :, :k]
    return float(np.take_along_axis(t, top, axis=2).sum() / t.sum())
def forward(z): return np.maximum(z @ W1 + b1, 0) @ W2 + b2
BATCH, LR, step, hist = 1024, 1e-3, 0, []
for epoch in range(EPOCHS):
    perm = rng.permutation(tr); lr = LR * (0.5 ** (epoch // 4)); loss_sum = 0.0
    for a in range(0, len(perm) - BATCH + 1, BATCH):
        rows = perm[a:a + BATCH]; z = (X[rows] - mean) / std; y = Y[nxt[rows]].astype(np.float32)
        h = np.maximum(z @ W1 + b1, 0); logit = h @ W2 + b2; p = 1 / (1 + np.exp(-logit))
        loss_sum += float(-(y * np.log(p + 1e-7) + (1 - y) * np.log(1 - p + 1e-7)).mean())
        g = (p - y) / (BATCH * K) * K                     # mean over batch, sum over outputs
        gW2 = h.T @ g; gb2 = g.sum(0); gh = (g @ W2.T) * (h > 0); gW1 = z.T @ gh; gb1 = gh.sum(0)
        step += 1
        for i, (prm, grad) in enumerate(zip(params, (gW1, gb1, gW2, gb2))):
            m[i] = 0.9 * m[i] + 0.1 * grad; v[i] = 0.999 * v[i] + 0.001 * grad * grad
            prm -= lr * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
    r = recall_at(forward(Zva), Yva)
    hist.append(dict(epoch=epoch + 1, train_bce=loss_sum / (len(perm) // BATCH), validation_recall16=r, seconds=round(time.time() - t0)))
    print(hist[-1], flush=True)
np.savez(out + f'/next_pass_mlp_h{HIDDEN}.npz', mean=mean, std=std, W1=W1, b1=b1, W2=W2, b2=b2)
json.dump(dict(hidden=HIDDEN, history=hist, ridge_reference_recall16=0.5839), open(out + f'/next_pass_mlp_h{HIDDEN}.json', 'w'), indent=1)
