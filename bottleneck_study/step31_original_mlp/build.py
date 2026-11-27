"""Table behind the page "Original runtime: MLP head against no head" (CPU only).
usage: build.py ROOT            (ROOT = experiments/bottleneck_20261123T011513Z)
Reads step30_graphs/all_requests.csv (one line per measured request, written by collect.py) and keeps two configurations
of the ORIGINAL runtime only (LRU eviction, original host path), from the runs step26_sweeps/orig_slots<N>:
  No head    mode 'demand':  an expert is copied only when a layer finds it missing
  MLP head   mode 'new_mlp': the default prefetch policy with the team's MLP head (top 8 per layer, next 4 layers)
Ten benchmark prompts, 96 output tokens, cache emptied before each request, one repetition.

Measures (means over the prompts of one run and mode):
  latency_s, ttft_s   request latency, time to first token
  copies              expert copies per request (demand + prefetch); demand_copies, prefetched, unused (prefetched, never used)
  hit_rate            100 x (1 - demand copies / expert uses); expert uses = hits + copies of the no-head request, same prompt
  ratio               mean over prompts of MLP-head latency / no-head latency on the same prompt; ratio_lo / ratio_hi =
                      lowest / highest prompt; faster = prompts on which the MLP head is faster
Accounting rows (fig 'oacct'), MLP head against no head:
  d_copies            change in copies per request;   copy_s = 0.7045 ms x d_copies (the time those copies take)
  d_latency_s         measured change in latency;     hidden_s = copy_s - d_latency_s (copy time not seen in latency)
A request is dropped if its time per pass outside copying is 40 ms above the run's lower quartile (host stall).
"""
import csv, json, re, statistics as st, sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1]); G = Path(__file__).resolve().parent
COPY_MS = 0.7045
req = [r for r in csv.DictReader(open(root / 'step30_graphs/all_requests.csv'))
       if r['step'] == 'step26_sweeps' and r['run'].startswith('orig_slots') and r['tokens'] == '96' and r['mode'] in ('demand', 'new_mlp')]
for r in req:
    for k in ('latency_ms', 'ttft_ms'): r[k] = float(r[k])
    for k in ('loads', 'hits', 'mandatory', 'speculative', 'unused', 'passes', 'slots'): r[k] = int(r[k])
by_run = defaultdict(list)
for r in req: by_run[r['run']].append(r)
runs = defaultdict(lambda: defaultdict(dict)); dropped = 0
for run, rs in by_run.items():
    other = sorted((r['latency_ms'] - COPY_MS * r['loads']) / r['passes'] for r in rs); base = other[len(other) // 4]
    for r in rs:
        if (r['latency_ms'] - COPY_MS * r['loads']) / r['passes'] > base + 40: dropped += 1; continue
        runs[r['slots']][r['mode']][r['prompt']] = r

slug = lambda *parts: '.'.join(re.sub('[^a-z0-9]+', '-', str(p).lower()).strip('-') for p in parts)
rows = []
for s in sorted(runs):
    none, mlp = runs[s]['demand'], runs[s]['new_mlp']; common = sorted(set(none) & set(mlp)); assert len(common) >= 8, (s, len(common))
    uses = {p: none[p]['hits'] + none[p]['loads'] for p in common}
    def measures(d):
        m = lambda f: st.mean(f(d[p]) for p in common)
        return dict(n=len(common), latency_s=round(m(lambda r: r['latency_ms']) / 1000, 3), ttft_s=round(m(lambda r: r['ttft_ms']) / 1000, 3),
                    copies=round(m(lambda r: r['loads'])), demand_copies=round(m(lambda r: r['mandatory'])), prefetched=round(m(lambda r: r['speculative'])),
                    unused=round(m(lambda r: r['unused'])), passes=round(m(lambda r: r['passes']), 1),
                    hit_rate=round(100 * st.mean(1 - d[p]['mandatory'] / uses[p] for p in common), 1))
    a, b = measures(none), measures(mlp)
    q = [mlp[p]['latency_ms'] / none[p]['latency_ms'] for p in common]
    b.update(ratio=round(st.mean(q), 4), ratio_lo=round(min(q), 4), ratio_hi=round(max(q), 4), faster=f'{sum(v < 1 for v in q)}/{len(common)}',
             change_pct=round(100 * (st.mean(q) - 1), 1))
    run = f'step26_sweeps/orig_slots{s}'
    rows.append(dict(key=slug('orig', 'no-head', s), fig='orig', series='No head', x=s, xlabel=f'{s:,}', slots=s, run=run + ' [demand]', **a))
    rows.append(dict(key=slug('orig', 'mlp-head', s), fig='orig', series='MLP head', x=s, xlabel=f'{s:,}', slots=s, run=run + ' [new_mlp]', **b))
    for lab, v in (('No head: all copies', a['copies']), ('MLP head: all copies', b['copies']), ('MLP head: prefetched', b['prefetched']),
                   ('MLP head: prefetched, never used', b['unused'])):
        rows.append(dict(key=slug('ocopies', lab, s), fig='ocopies', series=lab, x=s, xlabel=f'{s:,}', slots=s, count=v, run=run))
    rows.append(dict(key=slug('otable', s), fig='otable', series=f'{s:,}', x=s, xlabel=f'{s:,}', slots=s, run=run, lat_none=a['latency_s'], lat_mlp=b['latency_s'],
                     ratio=b['ratio'], faster=b['faster'], copies_none=a['copies'], copies_mlp=b['copies'], prefetched=b['prefetched'], unused=b['unused'],
                     hit_none=a['hit_rate'], hit_mlp=b['hit_rate'], ttft_none=a['ttft_s'], ttft_mlp=b['ttft_s']))
    d_copies = b['copies'] - a['copies']; copy_s = round(COPY_MS * d_copies / 1000, 2); d_lat = round(b['latency_s'] - a['latency_s'], 2)
    rows.append(dict(key=slug('oacct', s), fig='oacct', series=f'{s:,}', x=s, xlabel=f'{s:,}', slots=s, run=run, d_copies=d_copies, copy_s=copy_s,
                     d_latency_s=d_lat, hidden_s=round(copy_s - d_lat, 2), hidden_ms_pass=round(1000 * (copy_s - d_lat) / b['passes'], 1)))
keys = []
for r in rows:
    for k in r:
        if k not in keys: keys.append(k)
rows = [{k: r.get(k, '') for k in keys} for r in rows]
meta = [dict(label='build.py', value=open(__file__).read(), type='code', lang='python'),
        dict(label='Input', value='all_requests.csv: every measured request of the runs orig_slots64 to orig_slots3968'),
        dict(label='Requests', value=f'{len(req)} read, {dropped} dropped as host stalls')]
json.dump(dict(rows=rows, meta=meta), open(G / 'figures.json', 'w'), indent=0)
print(len(rows), 'rows;', len(req), 'requests,', dropped, 'dropped')
for r in rows:
    if r['fig'] == 'otable': print(r['xlabel'].rjust(6), r['lat_none'], r['lat_mlp'], r['ratio'], r['faster'], r['copies_none'], r['copies_mlp'], r['prefetched'], r['unused'], r['hit_none'], r['hit_mlp'])
for r in rows:
    if r['fig'] == 'oacct': print(r['xlabel'].rjust(6), r['d_copies'], r['copy_s'], r['d_latency_s'], r['hidden_s'], r['hidden_ms_pass'])
