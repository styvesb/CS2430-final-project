"""Summarise capacity_experiment output directories.
usage: script [--ref REFDIR] DIR [DIR ...]
Per directory, mode and length: means over measured requests, the paired per-prompt latency ratio
against demand in the same directory, and (with --ref) against the same mode in REFDIR."""
import json, sys, statistics as st
from collections import defaultdict
from pathlib import Path
MS = 0.7045
args = sys.argv[1:]; ref = None
if args[0] == '--ref': ref = args[1]; args = args[2:]

def load(d):
    rows = defaultdict(list)
    for line in open(Path(d) / 'measured.jsonl'):
        r = json.loads(line); ex = r['diagnostics']['measurement']['execution']; s = defaultdict(int, ex['scheduler']); lc = defaultdict(int, ex['load_lifecycle']['counts']); t = r['timing']
        rows[(r['mode'], r['max_tokens'], r.get('cache_state', 'cold'))].append(dict(prompt=r['prompt_id'], lat=t['request_latency_ms'], ttft=t['ttft_ms'],
            mpt=t['amortized_decode_ms_per_token_after_first'], loads=ex['cache_loads'], hits=ex['cache_hits'], mand=s['mandatory_loads'], spec=s['speculative_loads'],
            unused=lc['speculative_evicted_never_used'] + lc['speculative_resident_never_used'], passes=lc['completed_passes'], seq=r.get('sequence_index')))
    return rows

def per_prompt(xs, f='lat'):
    g = defaultdict(list)
    for x in xs: g[x['prompt']].append(x[f])
    return {p: st.mean(v) for p, v in g.items()}

def ratio(a, b, f='lat'):
    A, B = per_prompt(a, f), per_prompt(b, f); ps = sorted(set(A) & set(B))
    if not ps: return ''
    r = [B[p] / A[p] for p in ps]
    return f"{st.mean(r):.3f} [{min(r):.3f},{max(r):.3f}] {sum(x < 1 for x in r)}/{len(ps)}"

refrows = load(ref) if ref else None
out = {}
for d in args:
    rows = load(d); cfg = json.load(open(Path(d) / 'config.json'))
    print(f"\n== {Path(d).name}: slots {cfg['slots']} pages {cfg.get('pages', 1)} eviction {cfg.get('eviction_rule', 'lru')} fastpath {cfg.get('group_fastpath', False)} async_remap {cfg.get('async_remap', False)} warm {cfg.get('warm_sequence', False)} gpu_util {cfg['gpu_memory_utilization']}")
    print(f"{'mode':10s} {'tok':>3s} {'state':5s} {'n':>2s} {'lat_ms':>7s} {'ttft':>6s} {'ms/tok':>6s} {'loads':>6s} {'ld/pass':>7s} {'mand':>6s} {'spec':>6s} {'unused':>6s} {'copy%':>5s}  {'latency vs demand (per prompt)':32s} {'vs ref, same mode':30s}")
    for key in sorted(rows, key=lambda k: (k[1], k[2], k[0])):
        xs = rows[key]; m = lambda f: st.mean(x[f] for x in xs)
        vs_d = ratio(rows[('demand', key[1], key[2])], xs) if key[0] != 'demand' and ('demand', key[1], key[2]) in rows else ''
        vs_r = ratio(refrows[(key[0], key[1], 'cold')], xs) if refrows and (key[0], key[1], 'cold') in refrows else ''
        print(f"{key[0]:10s} {key[1]:3d} {key[2]:5s} {len(xs):2d} {m('lat'):7.0f} {m('ttft'):6.0f} {m('mpt'):6.1f} {m('loads'):6.0f} {st.mean(x['loads']/x['passes'] for x in xs):7.1f} {m('mand'):6.0f} {m('spec'):6.0f} {m('unused'):6.0f} {100*m('loads')*MS/m('lat'):5.1f}  {vs_d:32s} {vs_r:30s}")
        out[f"{Path(d).name}|{'|'.join(map(str, key))}"] = dict(n=len(xs), latency_ms=m('lat'), ttft_ms=m('ttft'), ms_per_token=m('mpt'), loads=m('loads'), mandatory=m('mand'), speculative=m('spec'), unused=m('unused'), vs_demand=vs_d, vs_ref=vs_r)
json.dump(out, open('summary_' + '_'.join(Path(d).name for d in args)[:80] + '.json', 'w'), indent=1)
