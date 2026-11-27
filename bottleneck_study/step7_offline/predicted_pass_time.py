"""Predicted steady-state time per verification pass = 0.70 ms x simulated loads/pass + 38 ms (latency_model.py fit,
fast path + async remap). Simulated loads are from the validation split (decode passes only, cold start per request).
The 'compute' share is the 38 ms that is not transfer; it is also the most a current-pass prefetcher could ever hide."""
import json
A, B = 0.7018, 38.1
rows = {}
def add(path, keep):
    for r in json.load(open(path))['rows']:
        if r['policy'] in keep: rows[(r['slots'], keep[r['policy']])] = r['loads_per_pass']
add('step7_offline/eviction_rules_validation.json', {'lru': 'LRU (runtime default)', 'enu/g0.9': 'ENU'})
add('step7_offline/eviction_next_pass_rate_p0.json', {'enu+next:rate/g0.9': 'ENU + learned next pass'})
add('step7_offline/eviction_horizon_validation.json', {'enu+horizon2/g0.9': 'next pass known exactly', 'enu+horizon30/g0.9': 'whole future known (Belady)'})
pol = ['LRU (runtime default)', 'ENU', 'ENU + learned next pass', 'next pass known exactly', 'whole future known (Belady)']
caps = sorted({c for c, _ in rows})
print(f"{'slots':>5s} {'GiB':>5s} | " + ' | '.join(f'{p:>27s}' for p in pol)); out = []
for c in caps:
    cells = []
    for p in pol:
        if (c, p) in rows:
            l = rows[(c, p)]; t = A * l + B; cells.append(f'{l:6.0f} ld {t:5.0f} ms {100 * B / t:3.0f}% cmp'); out.append(dict(slots=c, policy=p, loads_per_pass=l, ms_per_pass=t))
        else: cells.append(' ' * 27)
    print(f'{c:5d} {c * 9437184 / 2**30:5.1f} | ' + ' | '.join(cells))
json.dump(out, open('step7_offline/predicted_pass_time.json', 'w'), indent=1)
