"""Analyse step4 (single pool) and step5 (paged pool) runs together: tables and paired per-prompt comparisons.
usage: script STEP4_DIR STEP5_DIR"""
import json, sys, statistics as st
from collections import defaultdict
from pathlib import Path

step4, root = Path(sys.argv[1]), Path(sys.argv[2])
MS_PER_EXPERT = 0.7045  # measured pinned H2D time per 9 MiB expert (step2 link_bench)
configs = ['orig_slots64', 'proto_slots64', 'proto_slots768', 'proto_slots992', 'paged_2x992', 'paged_3x992']
rows = {}
for c in configs:
    for line in open((root if c.startswith('paged') else step4) / c / 'measured.jsonl'):
        r = json.loads(line)
        ex = r['diagnostics']['measurement']['execution']
        s = defaultdict(int, ex['scheduler'])
        lc = defaultdict(int, ex['load_lifecycle']['counts'])
        t = r['timing']
        rows.setdefault((c, r['mode'], r['max_tokens']), []).append(dict(
            prompt=r['prompt_id'], repeat=r['repeat'],
            lat=t['request_latency_ms'], ttft=t['ttft_ms'],
            mpt=t['amortized_decode_ms_per_token_after_first'],
            tokens=t['output_tokens'],
            loads=ex['cache_loads'], hits=ex['cache_hits'], misses=ex['cache_misses'],
            spec=s['speculative_loads'], mand=s['mandatory_loads'],
            passes=lc['completed_passes'],
            spec_unused=lc['speculative_evicted_never_used'] + lc['speculative_resident_never_used'],
            hits_on_spec=s['demand_hits_on_speculative_load'],
            mand_adm=s['mandatory_admission_ns'] / 1e6,
            ready_wait=s['demand_ready_wait_ns'] / 1e6,
            release_wait=s['release_wait_ns'] / 1e6,
            plan=(s['planning_admission_ns'] + s['planning_control_ns']) / 1e6,
            victim=s['victim_selection_ns'] / 1e6,
            ok=r.get('matches_midterm_tokens'),
        ))

def m(xs, k): return st.mean(x[k] for x in xs)

out = {'tables': {}, 'paired': {}}
print(f"{'config':15s} {'mode':8s} {'tok':>3s} {'n':>2s} {'lat_ms':>8s} {'ttft':>7s} {'ms/tok':>7s} {'loads':>7s} {'ld/pass':>7s} {'hits':>7s} {'spec':>6s} {'unused':>6s} {'copy_ms':>8s} {'copy%':>6s} {'other_ms':>8s}")
for key in sorted(rows, key=lambda k: (k[2], configs.index(k[0]), k[1])):
    xs = rows[key]
    lat, loads = m(xs, 'lat'), m(xs, 'loads')
    copy = loads * MS_PER_EXPERT
    d = dict(n=len(xs), latency_ms=lat, median_latency_ms=st.median(x['lat'] for x in xs),
             ttft_ms=m(xs, 'ttft'), ms_per_token=m(xs, 'mpt'), loads=loads,
             loads_per_pass=st.mean(x['loads'] / x['passes'] for x in xs),
             hits=m(xs, 'hits'), speculative_loads=m(xs, 'spec'), speculative_unused=m(xs, 'spec_unused'),
             hits_on_speculative=m(xs, 'hits_on_spec'),
             min_copy_ms=copy, min_copy_share=copy / lat, non_copy_ms=lat - copy,
             mandatory_admission_ms=m(xs, 'mand_adm'), demand_ready_wait_ms=m(xs, 'ready_wait'),
             release_wait_ms=m(xs, 'release_wait'), planning_ms=m(xs, 'plan'), victim_ms=m(xs, 'victim'),
             passes=m(xs, 'passes'), tokens=m(xs, 'tokens'))
    out['tables']['|'.join(map(str, key))] = d
    print(f"{key[0]:15s} {key[1]:8s} {key[2]:3d} {d['n']:2d} {lat:8.0f} {d['ttft_ms']:7.0f} {d['ms_per_token']:7.1f} {loads:7.0f} {d['loads_per_pass']:7.1f} {d['hits']:7.0f} {d['speculative_loads']:6.0f} {d['speculative_unused']:6.0f} {copy:8.0f} {100*copy/lat:6.1f} {lat-copy:8.0f}")

print("\nhost-side counters (ms/request): mandatory_admission, demand_ready_wait, release_wait, planning, victim")
for key in sorted(rows, key=lambda k: (k[2], configs.index(k[0]), k[1])):
    d = out['tables']['|'.join(map(str, key))]
    print(f"{key[0]:15s} {key[1]:8s} {key[2]:3d} {d['mandatory_admission_ms']:8.0f} {d['demand_ready_wait_ms']:8.0f} {d['release_wait_ms']:8.0f} {d['planning_ms']:8.0f} {d['victim_ms']:8.1f}")

def per_prompt(key, field='lat'):
    g = defaultdict(list)
    for x in rows[key]: g[x['prompt']].append(x[field])
    return {p: st.mean(v) for p, v in g.items()}

def paired(a, b, label, field='lat'):
    A, B = per_prompt(a, field), per_prompt(b, field)
    ps = sorted(set(A) & set(B))
    ratios = [B[p] / A[p] for p in ps]
    diffs = [B[p] - A[p] for p in ps]
    d = dict(n_prompts=len(ps), mean_a=st.mean(A[p] for p in ps), mean_b=st.mean(B[p] for p in ps),
             mean_ratio=st.mean(ratios), min_ratio=min(ratios), max_ratio=max(ratios),
             mean_diff=st.mean(diffs), prompts_b_faster=sum(r < 1 for r in ratios))
    out['paired'][label + ':' + field] = d
    print(f"{label:46s} {field:5s} n={d['n_prompts']:2d} a={d['mean_a']:8.1f} b={d['mean_b']:8.1f} ratio mean {d['mean_ratio']:.3f} [{d['min_ratio']:.3f}, {d['max_ratio']:.3f}] b<a on {d['prompts_b_faster']}/{len(ps)}")

print("\npaired per-prompt comparisons (b relative to a)")
for L in (24, 96):
    for c in ('proto_slots992', 'paged_2x992', 'paged_3x992'):
        for mode in ('demand', 'new_mlp', 'oracle'):
            for f in ('lat', 'ttft', 'mpt', 'loads'):
                paired(('proto_slots64', mode, L), (c, mode, L), f'{L}tok {mode}: proto64 -> {c}', f)
    for mode in ('demand', 'new_mlp', 'oracle'):
        for f in ('lat', 'mpt', 'loads'):
            paired(('proto_slots992', mode, L), ('paged_3x992', mode, L), f'{L}tok {mode}: proto992 -> paged_3x992', f)
    for f in ('lat', 'mpt', 'loads'):
        paired(('orig_slots64', 'demand', L), ('paged_3x992', 'demand', L), f'{L}tok demand: orig64 -> paged_3x992', f)
    for c in ('paged_2x992', 'paged_3x992'):
        for mode in ('new_mlp', 'oracle'):
            for f in ('lat', 'mpt', 'loads'):
                paired((c, 'demand', L), (c, mode, L), f'{L}tok {c}: demand -> {mode}', f)

bad = [(k, x['prompt']) for k, xs in rows.items() if k[2] == 24 for x in xs if x['ok'] is not True]
print("\n24-token records not matching midterm token IDs:", bad)
out['midterm_token_mismatches'] = len(bad)
json.dump(out, open(root / 'paged_analysis.json', 'w'), indent=1)
