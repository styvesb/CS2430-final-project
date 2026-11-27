"""Regenerate the pgfplots data files used by the midterm report figure.

Standard-library only; run from the repository root:

    python3 reports/midterm/figures/make_figure_data.py

Inputs (read-only, committed evidence):
  experiments/midterm_report_package/tables/audited_gpu_summary.csv
  experiments/vpr_system_20261106_v2/slots{8,64}/measured.jsonl
Outputs (overwritten; derived only): reports/midterm/figures/*.dat
"""
import csv
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SUMMARY = ROOT / 'experiments/midterm_report_package/tables/audited_gpu_summary.csv'
RAW = ROOT / 'experiments/vpr_system_20261106_v2'
MODES = ['demand', 'old_ridge', 'new_ridge', 'new_mlp', 'oracle', 'belady']
LABELS = {'demand': 'Demand', 'old_ridge': 'Ridge-350', 'new_ridge': 'Ridge-1463',
          'new_mlp': 'MLP-1463', 'oracle': 'Oracle', 'belady': 'Oracle+Belady'}

rows = {(int(r['slots']), r['mode']): r for r in csv.DictReader(open(SUMMARY))}

# (a) paired prompt-median latency ratio to demand with 95% prompt-bootstrap CI.
with open(OUT / 'ratios.dat', 'w') as f:
    f.write('idx label ratio64 lo64 hi64 ratio8 lo8 hi8\n')
    for i, mode in enumerate(MODES[1:]):
        vals = []
        for slots in (64, 8):
            r = rows[(slots, mode)]
            ratio = float(r['paired_prompt_median_latency_ratio'])
            vals += [ratio, ratio - float(r['ratio_ci_low']), float(r['ratio_ci_high']) - ratio]
        f.write(f'{i} {LABELS[mode]} ' + ' '.join(f'{v:.6f}' for v in vals) + '\n')

# (b) mean logical expert loads per request, split by origin and use.
# One file so a single stacked series covers both capacity groups (x 0-5: 64 slots, 7-12: 8 slots).
with open(OUT / 'loads.dat', 'w') as f:
    f.write('idx slots label mandatory spec_used spec_unused total\n')
    for offset, slots in ((0, 64), (7, 8)):
        for i, mode in enumerate(MODES):
            r = rows[(slots, mode)]
            loads, prefetch, used = (float(r[k]) for k in ('mean_loads', 'mean_prefetch', 'mean_used'))
            mandatory = loads - prefetch
            f.write(f'{i + offset} {slots} {LABELS[mode]} {mandatory/1e3:.4f} {used/1e3:.4f} '
                    f'{(prefetch-used)/1e3:.4f} {loads/1e3:.4f}\n')

# (c) per-request latency versus logical expert loads (all 360 measured requests).
fits = {}
for slots in (64, 8):
    xs, ys = [], []
    with open(OUT / f'scatter{slots}.dat', 'w') as f:
        f.write('loads latency_s mode\n')
        for line in open(RAW / f'slots{slots}/measured.jsonl'):
            r = json.loads(line)
            if r['kind'] != 'measured':
                continue
            x = r['diagnostics']['measurement']['execution']['cache_loads']
            y = r['timing']['request_latency_ms'] / 1e3
            xs.append(x); ys.append(y)
            f.write(f'{x/1e3:.4f} {y:.4f} {r["mode"]}\n')
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxy = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    sxx = sum((a - mx) ** 2 for a in xs)
    syy = sum((b - my) ** 2 for b in ys)
    fits[slots] = dict(n=len(xs), slope_ms_per_load=1e3 * sxy / sxx,
                       intercept_s=my - sxy / sxx * mx, r2=sxy * sxy / (sxx * syy))
json.dump(fits, open(OUT / 'latency_load_fit.json', 'w'), indent=2)
print(json.dumps(fits, indent=2))

# Two-parameter cost model on per-policy mean latency (text, Result 3):
#   mean_latency(policy) - mean_latency(demand) = m * d_mandatory_loads + s * d_prefetch_loads
# fitted by least squares (no intercept) over the five non-demand policies at each capacity.
model = {}
for slots in (64, 8):
    acc = {}
    for line in open(RAW / f'slots{slots}/measured.jsonl'):
        r = json.loads(line)
        if r['kind'] != 'measured':
            continue
        sched = r['diagnostics']['measurement']['execution']['scheduler']
        a = acc.setdefault(r['mode'], dict(lat=[], mand=[], spec=[]))
        a['lat'].append(r['timing']['request_latency_ms'])
        a['mand'].append(sched['mandatory_loads'])
        a['spec'].append(sched['speculative_loads'])
    mean = {k: {f: statistics.fmean(v) for f, v in a.items()} for k, a in acc.items()}
    d = mean['demand']
    pts = [(mean[k]['mand'] - d['mand'], mean[k]['spec'] - d['spec'], mean[k]['lat'] - d['lat'], k)
           for k in MODES[1:]]
    sxx = sum(x * x for x, _, _, _ in pts); syy = sum(y * y for _, y, _, _ in pts)
    sxy = sum(x * y for x, y, _, _ in pts)
    sxz = sum(x * z for x, _, z, _ in pts); syz = sum(y * z for _, y, z, _ in pts)
    det = sxx * syy - sxy * sxy
    m = (sxz * syy - syz * sxy) / det
    s = (syz * sxx - sxz * sxy) / det
    model[slots] = dict(
        ms_per_mandatory_load=m, ms_per_prefetch_load=s, breakeven_misses_avoided_per_prefetch=s / m,
        policies={k: dict(misses_avoided_per_prefetch=-x / y,
                          observed_pct=100 * z / d['lat'], predicted_pct=100 * (m * x + s * y) / d['lat'])
                  for x, y, z, k in pts})
json.dump(model, open(OUT / 'cost_model.json', 'w'), indent=2)
print(json.dumps(model, indent=2))
