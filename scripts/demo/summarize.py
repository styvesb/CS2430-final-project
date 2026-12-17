"""Print the demo summary: latency per policy, paired ratio to the default, expert copies, identical-output check.

  python scripts/demo/summarize.py experiments/demo/<session>
"""
import json
import statistics
import sys
from pathlib import Path

NAMES = {'demand@lru': 'Default (LRU)', 'demand@enu': 'ENU eviction only',
         'new_resid@resid_cal_enu_la1+lrn': 'Ours (admission + learned eviction)'}
out = Path(sys.argv[1])
rows = [json.loads(l) for l in open(out / 'measured.jsonl')]
modes = list(dict.fromkeys(r['mode'] for r in rows))
by = {}
for r in rows: by.setdefault((r['mode'], r['prompt_id']), []).append(r)
prompts = sorted({r['prompt_id'] for r in rows})
base = 'demand@lru'
lat = lambda m, p: statistics.mean(r['timing']['request_latency_ms'] for r in by[(m, p)]) / 1000
loads = lambda m, p: statistics.mean(r['diagnostics']['measurement']['execution']['cache_loads'] for r in by[(m, p)])
print(f"\n{'=' * 78}\nDEMO RESULT: 614 of 6,144 expert slots (10%), {len(prompts)} prompts, 24 tokens, cold cache\n{'=' * 78}")
print(f"{'Policy':38s} {'latency (s)':>11s} {'vs default':>11s} {'copies/req':>11s}")
for m in modes:
    mean = statistics.mean(lat(m, p) for p in prompts)
    ratio = mean / statistics.mean(lat(base, p) for p in prompts)
    print(f"{NAMES.get(m, m):38s} {mean:11.2f} {ratio:10.3f}x {statistics.mean(loads(m, p) for p in prompts):11.0f}")
same = all(r['token_ids'] == by[(base, p)][0]['token_ids'] for m in modes for p in prompts for r in by[(m, p)])
print(f"\nOutput tokens identical to the default for every policy and prompt: {'YES' if same else 'NO'}")
print("Report (10 prompts x 3 repetitions, Table 1): ENU only 0.756x, ours 0.712x the default.")
print(f"Raw results: {out}/measured.jsonl")
