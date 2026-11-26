"""Midterm benchmark against its reruns (CPU only).   usage: compare.py ROOT/step33_midterm_repro
midterm_reference/statistics_slots{8,64}.json are copies of the midterm run's statistics (experiments/vpr_system_20261106_v2).
Each rerun folder (team_code, prototype_flags_off) was produced by the same script, residency.system_benchmark:
six policies, ten prompts, 24 output tokens, three repetitions. Ratio = geometric mean over prompts of the policy's
three-run median divided by demand's three-run median on the same prompt (the midterm's statistic). Loads, used and unused
prefetches are means over the 30 measured requests (measured.jsonl), compared with the midterm's audited table values."""
import json, math, sys, statistics as st
from pathlib import Path
R = Path(sys.argv[1]); out = {}
MODES = ['demand', 'old_ridge', 'new_ridge', 'new_mlp', 'oracle', 'belady']
def ratio(stats, mode):
    a, b = stats[mode]['prompt_medians'], stats['demand']['prompt_medians']
    return math.exp(st.mean(math.log(a[p] / b[p]) for p in b))
def counters(path):
    rows = [json.loads(l) for l in open(path)]; res = {}
    for mode in MODES:
        ex = [r['diagnostics']['measurement']['execution'] for r in rows if r['mode'] == mode]
        if not ex: continue
        res[mode] = dict(n=len(ex), loads=st.mean(e['cache_loads'] for e in ex), prefetch=st.mean(e['scheduler']['speculative_loads'] for e in ex),
                         used=st.mean(e['load_lifecycle']['counts'].get('speculative_unique_used', 0) for e in ex))
    return res
for slots in (64, 8):
    ref = json.load(open(R / f'midterm_reference/statistics_slots{slots}.json'))
    print(f'\n{slots} slots'); print(f"{'policy':10s} {'source':22s} {'n':>3s} {'mean s':>8s} {'median s':>8s} {'ratio':>7s} {'loads':>8s} {'prefetch':>8s} {'used %':>6s}")
    for mode in MODES:
        print(f"{mode:10s} {'midterm':22s} {ref[mode]['n']:3d} {ref[mode]['mean_ms']/1000:8.3f} {ref[mode]['median_ms']/1000:8.3f} {ratio(ref, mode):7.4f}")
        out[f'{slots}|{mode}|midterm'] = dict(mean_s=ref[mode]['mean_ms'] / 1000, median_s=ref[mode]['median_ms'] / 1000, ratio=ratio(ref, mode))
        for run in ('team_code', 'prototype_flags_off'):
            f = R / run / f'slots{slots}/statistics.json'
            if not f.exists(): continue
            s = json.load(open(f)); c = counters(R / run / f'slots{slots}/measured.jsonl')[mode]
            used = 100 * c['used'] / c['prefetch'] if c['prefetch'] else float('nan')
            print(f"{'':10s} {run:22s} {s[mode]['n']:3d} {s[mode]['mean_ms']/1000:8.3f} {s[mode]['median_ms']/1000:8.3f} {ratio(s, mode):7.4f} {c['loads']:8.1f} {c['prefetch']:8.1f} {used:6.2f}"
                  f"   mean {100*(s[mode]['mean_ms']/ref[mode]['mean_ms']-1):+.2f}%  ratio {ratio(s, mode)-ratio(ref, mode):+.4f}")
            out[f'{slots}|{mode}|{run}'] = dict(mean_s=s[mode]['mean_ms'] / 1000, median_s=s[mode]['median_ms'] / 1000, ratio=ratio(s, mode), loads=c['loads'], prefetch=c['prefetch'], used_pct=used)
json.dump(out, open(R / 'comparison.json', 'w'), indent=1)
