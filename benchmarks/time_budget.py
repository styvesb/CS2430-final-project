"""Where the request time goes, from counters every capacity_experiment run already records.
usage: time_budget.py [--tokens 96] [--modes demand,next_ridge] DIR [DIR ...]

Per directory and mode (means over measured requests of the chosen length, in ms):
  lat        request latency                         ttft     time to first token (prefill pass)
  late/pass  ms per verification pass over the second half of the request (cold-start effects gone)
  loads      expert loads in the request             link     loads x 0.7045 ms = time the PCIe link needs for them
  wait       scheduler counter demand_ready_wait: compute blocked until a needed expert has arrived
  admit      mandatory_admission: host time choosing victims and submitting loads
  release    release_wait: host time waiting on reader completion before a slot may be reused
  plan       planning_admission + planning_control + planning_release_wait (prefetch work)
  rest       lat - wait - admit - release - plan
CAUTION: 'wait' is only the explicit wait inside the scheduler. Most of the time lost to transfers is NOT in it:
it surfaces as implicit blocking (the slot-index copy and the routing .cpu() sync queue behind pending transfers),
which lands in 'rest'. So 'rest' is not GPU compute. For the real split use latency_model.py, which fits
latency = a*loads + b*passes and recovers a = 0.70 ms (the link cost of one load) with R2 > 0.997.
'link' = the transfer work itself.
"""
import json, sys, statistics as st
from collections import defaultdict
from pathlib import Path
MS = 0.7045
args = sys.argv[1:]; tokens = 96; modes = None
while args and args[0].startswith('--'):
    if args[0] == '--tokens': tokens = int(args[1])
    if args[0] == '--modes': modes = args[1].split(',')
    args = args[2:]
out = {}
print(f"{'run':24s} {'mode':10s} {'state':5s} {'n':>2s} {'lat':>7s} {'ttft':>6s} {'late/pass':>9s} {'loads':>6s} {'link':>7s} {'wait':>7s} {'admit':>6s} {'release':>7s} {'plan':>6s} {'rest':>6s}  {'wait%':>5s} {'host%':>5s} {'rest%':>5s}")
for d in args:
    rows = defaultdict(list)
    for line in open(Path(d) / 'measured.jsonl'):
        r = json.loads(line)
        if r['max_tokens'] != tokens or (modes and r['mode'] not in modes): continue
        ex = r['diagnostics']['measurement']['execution']; s = defaultdict(int, ex['scheduler']); t = r['timing']
        ev = [e['elapsed_ms'] for e in t['delivery_events']]; half = len(ev) // 2
        rows[(r['mode'], r.get('cache_state', 'cold'))].append(dict(
            lat=t['request_latency_ms'], ttft=t['ttft_ms'], late=(ev[-1] - ev[half]) / max(len(ev) - 1 - half, 1), loads=ex['cache_loads'],
            wait=s['demand_ready_wait_ns'] / 1e6, admit=s['mandatory_admission_ns'] / 1e6, release=s['release_wait_ns'] / 1e6,
            plan=(s['planning_admission_ns'] + s['planning_control_ns'] + s['planning_release_wait_ns']) / 1e6))
    for key in sorted(rows):
        xs = rows[key]; m = {f: st.mean(x[f] for x in xs) for f in xs[0]}
        host = m['admit'] + m['release'] + m['plan']; rest = m['lat'] - m['wait'] - host
        print(f"{Path(d).name:24s} {key[0]:10s} {key[1]:5s} {len(xs):2d} {m['lat']:7.0f} {m['ttft']:6.0f} {m['late']:9.1f} {m['loads']:6.0f} {m['loads'] * MS:7.0f} {m['wait']:7.0f} {m['admit']:6.0f} {m['release']:7.0f} {m['plan']:6.0f} {rest:6.0f}  {100 * m['wait'] / m['lat']:5.1f} {100 * host / m['lat']:5.1f} {100 * rest / m['lat']:5.1f}")
        out[f"{Path(d).name}|{key[0]}|{key[1]}"] = dict(n=len(xs), **m, link_ms=m['loads'] * MS, rest_ms=rest)
json.dump(out, open(f'time_budget_{tokens}tok.json', 'w'), indent=1)
