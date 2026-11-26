"""When is the PCIe link idle? From linklog.jsonl (one row per diagnostic request, written by this folder's runner).
usage: analyze_linklog.py DIR [DIR ...]

Every expert load carries a CUDA timing event on the transfer stream, so load_done_ms is the GPU-side completion time
of each load in submission order (the stream is FIFO). The interval between two completions is the copy itself
(~0.70 ms) plus any time the link waited for the next load to be submitted. That waiting time is classed by what
separates the two loads:
  pass     the next load belongs to a later verification pass (end of one pass, sampling, draft, start of the next)
  layer    same pass, later running layer (the layer's compute and the host work between layers)
  within   same pass and layer (the host submitted the next load later than the link was free: host-bound)
Speculative (prefetch) loads are submitted while an earlier layer runs; their running layer is used for the class.
Also printed: per-layer GPU intervals (completion of one layer's kernel to the next) regressed on the layer's loads.
"""
import json, sys, statistics as st
from collections import defaultdict
from pathlib import Path
import numpy as np

out = {}
for d in sys.argv[1:]:
    rows = [json.loads(l) for l in open(Path(d) / 'linklog.jsonl')]
    groups = defaultdict(list)
    for r in rows: groups[r['mode']].append(r)
    print('=' * 150); print(d)
    print(f"{'mode':10s} {'n':>2s} {'latency':>8s} {'passes':>6s} {'loads':>6s} {'spec':>5s} {'copy ms':>7s} | per pass (ms): {'pass':>6s} {'link busy':>9s} {'idle:pass':>9s} {'idle:layer':>10s} {'idle:within':>11s} {'idle total':>10s} | "
          f"{'gap>5ms/pass':>12s} | layer fit: {'ms/layer':>8s} {'ms/load':>7s} {'first layer':>11s}")
    for mode, rs in groups.items():
        acc = defaultdict(list)
        for r in rs:
            t = np.array(r['load_done_ms']); n = len(t)
            p = np.array(r['load_pass']); run = np.array(r['load_running_layer']); spec = np.array(r['load_speculative'])
            sub = np.array(r['load_submitted_ms'])
            dt = np.diff(t, prepend=0.0)
            backlog = np.zeros(n, bool); backlog[1:] = sub[1:] < t[:-1] - 0.05      # submitted while the previous copy was still running (clocks aligned at the start marker)
            copy = float(np.median(dt[backlog])) if backlog.sum() > 50 else 0.7045
            idle = np.clip(dt - copy, 0, None)
            new_pass = np.zeros(n, bool); new_pass[1:] = p[1:] != p[:-1]; new_pass[0] = True
            new_layer = np.zeros(n, bool); new_layer[1:] = (run[1:] != run[:-1]) & ~new_pass[1:]
            within = ~new_pass & ~new_layer
            lp = np.array(r['layer_pass']); lid = np.array(r['layer_id']); done = np.array(r['layer_done_ms']); before = np.array(r['layer_loads_before'])
            passes = len(set(lp.tolist()))
            # decode passes only for the per-layer fit (the first pass is prefill: many rows, ~3,000 loads)
            first = lp == lp.min()
            loads_in = np.diff(np.append(before, n))                                  # loads submitted from this layer's prepare to the next one's
            gap = np.diff(done, prepend=0.0)
            sel = ~first & (lid > 0)
            A = np.stack([np.ones(sel.sum()), loads_in[sel]], axis=1)
            coef, *_ = np.linalg.lstsq(A, gap[sel], rcond=None)
            sel0 = ~first & (lid == 0)
            acc['lat'].append(r['latency_ms']); acc['passes'].append(passes); acc['loads'].append(n); acc['spec'].append(int(spec.sum())); acc['copy'].append(copy)
            acc['pass_ms'].append(float(done[-1]) / passes)
            acc['busy'].append(n * copy / passes)
            acc['idle_pass'].append(float(idle[new_pass].sum()) / passes); acc['idle_layer'].append(float(idle[new_layer].sum()) / passes)
            acc['idle_within'].append(float(idle[within].sum()) / passes); acc['idle'].append(float(idle.sum()) / passes)
            acc['big'].append(float((idle > 5).sum()) / passes)
            acc['per_layer'].append(float(coef[0])); acc['per_load'].append(float(coef[1]))
            acc['first_layer'].append(float(np.median(gap[sel0] - coef[1] * loads_in[sel0])))
            acc['idle_pass_median'].append(float(np.median(idle[new_pass][1:])) if new_pass.sum() > 2 else 0.0)
        m = {k: st.mean(v) for k, v in acc.items()}
        print(f"{mode:10s} {len(rs):2d} {m['lat']:8.0f} {m['passes']:6.1f} {m['loads']:6.0f} {m['spec']:5.0f} {m['copy']:7.3f} | {'':14s} {m['pass_ms']:6.1f} {m['busy']:9.1f} {m['idle_pass']:9.1f} {m['idle_layer']:10.1f} "
              f"{m['idle_within']:11.1f} {m['idle']:10.1f} | {m['big']:12.2f} | {'':10s} {m['per_layer']:8.3f} {m['per_load']:7.3f} {m['first_layer']:11.1f}")
        out[f'{Path(d).name}|{mode}'] = m
json.dump(out, open(Path(sys.argv[1]).parent / 'linklog_summary.json', 'w'), indent=1)
