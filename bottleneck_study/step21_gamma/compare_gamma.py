"""Speculation depth comparison. usage: compare_gamma.py REFERENCE_DIR(depth 2) DIR [DIR ...]
Per run: demand-mode measured requests at 96 tokens, paired by prompt with the depth-2 run (same cache size, same code path)."""
import json, sys, statistics as st
def load(d):
    out = {}
    for line in open(d + '/requests.jsonl'):
        r = json.loads(line)
        if r['kind'] != 'measured' or r['mode'] != 'demand' or r['max_tokens'] != 96: continue
        m = r['diagnostics']['measurement']; ex = m['execution']; sp = m['speculation']
        out[r['prompt_id']] = dict(lat=r['timing']['request_latency_ms'], ttft=r['timing']['ttft_ms'], loads=ex['cache_loads'], uses=ex['cache_hits'] + ex['cache_misses'],
                                   passes=ex['load_lifecycle']['counts']['completed_passes'], proposed=sp['proposed_tokens'], accepted=sp['accepted_tokens'], tokens=r['token_ids'])
    return out
ref = load(sys.argv[1])
print(f"{'run':28s} {'n':>2s} {'latency':>8s} {'vs depth 2':>22s} {'faster':>6s} {'passes':>6s} {'loads':>6s} {'uses':>6s} {'ms/pass':>7s} {'loads/pass':>10s} {'accept':>6s} {'same tokens':>11s}")
for d in sys.argv[1:]:
    run = load(d); ids = [p for p in ref if p in run]
    ratios = [run[p]['lat'] / ref[p]['lat'] for p in ids]; mean = lambda k: st.mean(run[p][k] for p in ids)
    decode = st.mean((run[p]['lat'] - run[p]['ttft']) / (run[p]['passes'] - 1) for p in ids)
    acc = sum(run[p]['accepted'] for p in ids) / max(sum(run[p]['proposed'] for p in ids), 1)
    same = sum(run[p]['tokens'] == ref[p]['tokens'] for p in ids)
    print(f"{d.split('/')[-1]:28s} {len(ids):2d} {mean('lat'):8.0f} {st.mean(ratios):6.3f} [{min(ratios):.3f},{max(ratios):.3f}] {sum(x < 1 for x in ratios):3d}/{len(ids):<2d} {mean('passes'):6.1f} {mean('loads'):6.0f} {mean('uses'):6.0f} "
          f"{decode:7.1f} {mean('loads') / mean('passes'):10.1f} {acc:6.3f} {same:8d}/{len(ids)}")
