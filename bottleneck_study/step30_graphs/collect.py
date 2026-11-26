"""Collect every measured request of every run folder into one table (CPU only, reads measured.jsonl + config.json).
usage: collect.py ROOT OUT.csv
One row per measured request: run, configuration (slots, eviction rule, host fixes, speculation depth, prompt set),
mode, prompt, latency, loads, hits, hit rate (hits / (hits + loads) as counted by the cache), passes, prefetch counters.
"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path

root, out = Path(sys.argv[1]), sys.argv[2]
rows = []
for cfgp in sorted(root.glob('step*/*/config.json')):
    d = cfgp.parent; mp = d / 'measured.jsonl'
    if not mp.exists(): continue
    cfg = json.load(open(cfgp))
    src = Path(cfg.get('source_root', '')).name
    base = dict(step=d.parent.name, run=d.name, slots=cfg['slots'], pages=cfg.get('pages', 1), eviction=cfg.get('eviction_rule', 'lru'),
                fastpath=int(bool(cfg.get('group_fastpath', False))), async_remap=int(bool(cfg.get('async_remap', False))), plan_fast=int(bool(cfg.get('plan_fast', False))),
                gamma=cfg.get('gamma', 2), warm=int(bool(cfg.get('warm_sequence', False))), heldout=int(bool(cfg.get('prompt_source'))),
                decay=cfg.get('eviction_decay', ''), lookahead=cfg.get('lookahead') or '', gpu_util=cfg['gpu_memory_utilization'], tree=src)
    for line in open(mp):
        r = json.loads(line); ex = r['diagnostics']['measurement']['execution']; s = defaultdict(int, ex['scheduler']); lc = defaultdict(int, ex['load_lifecycle']['counts']); t = r['timing']
        loads, hits = ex['cache_loads'], ex['cache_hits']
        rows.append(dict(base, mode=r['mode'], tokens=r['max_tokens'], cache_state=r.get('cache_state', 'cold'), prompt=r['prompt_id'], latency_ms=round(t['request_latency_ms'], 2),
                         ttft_ms=round(t['ttft_ms'], 2), loads=loads, hits=hits, misses=ex.get('cache_misses', ''), mandatory=s['mandatory_loads'], speculative=s['speculative_loads'],
                         unused=lc['speculative_evicted_never_used'] + lc['speculative_resident_never_used'], passes=lc['completed_passes'],
                         output_tokens=r.get('output_tokens', r.get('completion_tokens', ''))))
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), 'requests from', len({(r['step'], r['run']) for r in rows}), 'runs ->', out)
