"""Fit request latency = a * loads + b * passes + c over individual measured requests (both lengths, all modes given).
usage: latency_model.py LABEL DIR [DIR ...]   (repeat groups separated by '--')
a is the wall-clock cost of one expert load (the link needs 0.7045 ms for one), b the per-pass cost that is not
transfer (GPU compute + host work), c the per-request constant. Passes include the prefill pass."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
groups = []; cur = []
for a in sys.argv[1:] + ['--']:
    if a == '--':
        if cur: groups.append(cur)
        cur = []
    else: cur.append(a)
out = {}
for g in groups:
    label, dirs = g[0], g[1:]; X = []; y = []; tag = []
    for d in dirs:
        for line in open(Path(d) / 'measured.jsonl'):
            r = json.loads(line); ex = r['diagnostics']['measurement']['execution']
            if r.get('cache_state', 'cold') != 'cold': continue
            X.append([ex['cache_loads'], ex['load_lifecycle']['counts']['completed_passes'], 1.0]); y.append(r['timing']['request_latency_ms']); tag.append(r['mode'])
    X = np.array(X); y = np.array(y); tag = np.array(tag)
    for name, sel in [('demand only', tag == 'demand'), ('no-prefetch modes', np.isin(tag, ['demand', 'next_ridge'])), ('all modes', np.ones(len(y), bool))]:
        if sel.sum() < 6: continue
        coef, *_ = np.linalg.lstsq(X[sel], y[sel], rcond=None); pred = X[sel] @ coef; res = y[sel] - pred
        r2 = 1 - (res ** 2).sum() / ((y[sel] - y[sel].mean()) ** 2).sum()
        print(f"{label:28s} {name:18s} n={sel.sum():4d}  ms/load {coef[0]:.4f}  ms/pass {coef[1]:7.2f}  const {coef[2]:8.1f}  R2 {r2:.4f}  median |err| {np.median(np.abs(res)):6.1f} ms ({100 * np.median(np.abs(res) / y[sel]):.1f}%)  loads {X[sel][:, 0].min():.0f}-{X[sel][:, 0].max():.0f}")
        out[f'{label}|{name}'] = dict(n=int(sel.sum()), ms_per_load=float(coef[0]), ms_per_pass=float(coef[1]), const_ms=float(coef[2]), r2=float(r2))
    if 'all modes' in ''.join(out) and (np.isin(tag, ['oracle', 'new_mlp'])).any():
        coef = np.array([out[f'{label}|demand only'][k] for k in ('ms_per_load', 'ms_per_pass', 'const_ms')])
        for m in sorted(set(tag)):
            s = tag == m; print(f"{'':28s}   residual vs demand-only fit, mode {m:10s}: mean {np.mean(y[s] - X[s] @ coef):8.1f} ms per request, {np.mean((y[s] - X[s] @ coef) / X[s][:, 1]):6.2f} ms per pass")
json.dump(out, open('latency_model.json', 'w'), indent=1)
