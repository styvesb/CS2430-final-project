"""Build the table behind the result graphs (CPU only).
usage: build_data.py ROOT            (ROOT = experiments/bottleneck_20261123T011513Z)
Reads all_requests.csv beside this script (written by collect.py from every run's measured.jsonl) and the offline result
files, writes figures.json beside this script = {rows, meta}. One row = one plotted point: fig (which graph), series, x,
and the measures. All GPU numbers: 96 output tokens, cache emptied before each request, one repetition.

Measures per (run, mode), over the run's prompts:
  latency_s      mean request latency
  loads          mean expert loads per request (demand + prefetch)
  demand_loads   loads a layer had to wait for; prefetch_loads, unused (prefetched, never used)
  hit_rate       1 - demand_loads / expert uses, in percent: the share of expert uses that did not wait for a load.
                 Expert uses = hits + loads of the demand request for the same prompt (see n_uses)
  ratio          mean over prompts of latency / reference latency on the same prompt (reference named in ref);
                 ratio_lo / ratio_hi = lowest / highest prompt; faster = prompts faster than the reference;
                 change_pct = 100 x (ratio - 1), negative = faster; step_change_pct = the same against the row above
Requests in the host-stall regime (non-transfer time per pass 40 ms above the run's lower quartile) are dropped;
'stalled' counts them.
"""
import csv, json, re, statistics as st, sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1]); G = Path(__file__).resolve().parent     # step30_graphs: the page made after the pivot
req = [r for r in csv.DictReader(open(G / 'all_requests.csv')) if r['tokens'] == '96']
for r in req:
    for k in ('latency_ms', 'ttft_ms'): r[k] = float(r[k])
    for k in ('loads', 'hits', 'mandatory', 'speculative', 'unused', 'passes', 'slots', 'gamma'): r[k] = int(r[k])
    r['id'] = f"{r['step']}/{r['run']}"

# Expert uses per request = hits + loads of the demand request for the same prompt. The count is the same in every
# run at a given speculation depth, except below 512 slots, where a prefill layer needs more experts than the pool
# holds and is served in pieces (an expert can then be looked up twice). So: the same run's demand request when it
# has one, otherwise the count shared by all runs of that size class.
uses, uses_run = {}, {}
for r in req:
    if r['mode'] == 'demand' and r['cache_state'] == 'cold':
        k = (r['prompt'], r['gamma'], r['slots'] < 512); u = r['hits'] + r['loads']
        if r['slots'] >= 512: assert uses.setdefault(k, u) == u, (k, u, uses[k])
        else: uses.setdefault(k, u)
        uses_run[(r['id'], r['prompt'])] = u
def n_uses(r): return uses_run.get((r['id'], r['prompt'])) or uses[(r['prompt'], r['gamma'], r['slots'] < 512)]

runs = defaultdict(lambda: defaultdict(dict))            # run id -> mode -> prompt -> request (cold) ; warm kept apart
warm = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
stalled = defaultdict(int)
by_run = defaultdict(list)
for r in req: by_run[r['id']].append(r)
for rid, rs in by_run.items():
    nt = sorted((r['latency_ms'] - 0.7045 * r['loads']) / r['passes'] for r in rs)
    base = nt[len(nt) // 4]
    for r in rs:
        if len(rs) >= 8 and (r['latency_ms'] - 0.7045 * r['loads']) / r['passes'] > base + 40: stalled[rid] += 1; continue
        if r['cache_state'] == 'warm': warm[rid][r['mode']][r['prompt']].append(r)
        elif r['warm'] == '0': runs[rid][r['mode']][r['prompt']] = r

def first(cands):
    """cands: [(run id, mode)]; the first that exists."""
    for rid, mode in cands:
        if rid in runs and mode in runs[rid]: return rid, mode
    return None

rows = []
def slug(*parts): return '.'.join(re.sub('[^a-z0-9]+', '-', str(p).lower()).strip('-') for p in parts)
def point(fig, series, x, cands, ref=None, xlabel=None, prompts=None, **extra):
    """Add one point. ref: list of (run, mode) candidates for the paired reference. prompts: restrict to these."""
    hit = first(cands)
    if not hit: return None
    rid, mode = hit; rs = runs[rid][mode]
    if prompts is not None: rs = {p: r for p, r in rs.items() if p in prompts}
    if not rs: return None
    m = lambda f: st.mean(f(r) for r in rs.values())
    row = dict(key=slug(fig, series, x), fig=fig, series=series, x=x, xlabel=str(xlabel if xlabel is not None else x), n=len(rs),
               latency_s=round(m(lambda r: r['latency_ms']) / 1000, 3), ttft_s=round(m(lambda r: r['ttft_ms']) / 1000, 3),
               loads=round(m(lambda r: r['loads'])), demand_loads=round(m(lambda r: r['mandatory'])),
               prefetch_loads=round(m(lambda r: r['speculative'])), unused=round(m(lambda r: r['unused'])), passes=round(m(lambda r: r['passes']), 1),
               hit_rate=round(100 * m(lambda r: 1 - r['mandatory'] / n_uses(r)), 2),
               slots=next(iter(rs.values()))['slots'], run=f"{rid} [{mode}]", stalled=stalled.get(rid, 0), ratio='', ratio_lo='', ratio_hi='', faster='', ref='')
    rhit = first(ref) if ref else None
    if rhit:
        ref_rs = runs[rhit[0]][rhit[1]]; common = sorted(set(rs) & set(ref_rs))
        if common:
            q = [rs[p]['latency_ms'] / ref_rs[p]['latency_ms'] for p in common]
            row.update(ratio=round(st.mean(q), 4), ratio_lo=round(min(q), 4), ratio_hi=round(max(q), 4), faster=f"{sum(v < 1 for v in q)}/{len(common)}", ref=f"{rhit[0]} [{rhit[1]}]")
            row.update(change_pct=round(100 * (st.mean(q) - 1), 1), change_lo=round(100 * (min(q) - 1), 1), change_hi=round(100 * (max(q) - 1), 1))
    row.update(extra); rows.append(row); return row

S26 = 'step26_sweeps/'
GATE, RATE, DUAL, DUALG = 'new_mlp:16:0.85:1::200', 'new_mlp:16:0.85:1', 'dual:16:0.85:1', 'dual:16:0.85:1::200'

# ---- 1. stacked optimizations -------------------------------------------------------------------------------------
def ladder(fig, steps):
    """steps: [(label, candidates)]. Uses the prompts every available step has; ratio = against the first step, and
    step = against the step before."""
    have = [(lab, first(c)) for lab, c in steps]; have = [(lab, h) for lab, h in have if h]
    common = set.intersection(*[set(runs[h[0]][h[1]]) for _, h in have])
    prev = None
    for i, (lab, h) in enumerate(have):
        row = point(fig, lab, i, [h], ref=[have[0][1]], prompts=common)
        if prev:
            a, b = runs[h[0]][h[1]], runs[prev[0]][prev[1]]
            row['step_change_pct'] = round(100 * (st.mean(a[p]['latency_ms'] / b[p]['latency_ms'] for p in common) - 1), 1)
        else: row['step_change_pct'] = ''
        prev = h

ladder('ladder768', [
    ('Original runtime', [(S26 + 'orig_slots768', 'demand'), ('step6_midband/slots768', 'demand')]),
    ('+ expected-next-use eviction', [(S26 + 'enu_nofix_slots768', 'demand'), ('step10_eviction/enu_slots768', 'demand')]),
    ('+ host-path fixes', [(S26 + 'stack_slots768', 'demand'), ('step15_next_runtime/next_slots768', 'demand')]),
    ('+ next-pass head for eviction', [(S26 + 'stack_slots768', 'next_ridge'), ('step15_next_runtime/next_slots768', 'next_ridge')]),
    ('+ link-aware prefetch (MLP head)', [(S26 + 'stack_slots768', DUAL), ('step24_prefetch/dual_slots768', DUAL)])])
ladder('ladder2976', [
    ('Original runtime', [(S26 + 'orig_slots2976', 'demand'), ('step5_paged/paged_3x992', 'demand')]),
    ('+ expected-next-use eviction', [(S26 + 'enu_nofix_slots2976', 'demand')]),
    ('+ host-path fixes', [(S26 + 'stack_slots2976', 'demand'), ('step12_combined/all_slots2976', 'demand')]),
    ('+ next-pass head for eviction', [(S26 + 'stack_slots2976', 'next_ridge')]),
    ('+ link-aware prefetch (MLP head)', [(S26 + 'stack_slots2976', DUALG)])])
ladder('ladder64', [
    ('Original runtime', [(S26 + 'orig_slots64', 'demand'), ('step4_capacity/proto_slots64', 'demand')]),
    ('+ eviction rule and host-path fixes', [(S26 + 'stack_slots64', 'demand'), ('step12_combined/all_slots64_fixed', 'demand')]),
    ('+ next-pass head for eviction', [(S26 + 'stack_slots64', 'next_ridge')]),
    ('+ link-aware prefetch (MLP head)', [(S26 + 'stack_slots64', DUALG)])])

# each change alone, against the original runtime at the same cache size
for s in (768, 2976):
    orig = [(S26 + f'orig_slots{s}', 'demand'), ('step6_midband/slots768', 'demand') if s == 768 else ('step5_paged/paged_3x992', 'demand')]
    full = [(S26 + f'stack_slots{s}', 'demand'), ('step15_next_runtime/next_slots768', 'demand') if s == 768 else ('step12_combined/all_slots2976', 'demand')]
    for i, (lab, c) in enumerate([('Eviction rule only', [(S26 + f'enu_nofix_slots{s}', 'demand'), ('step10_eviction/enu_slots768', 'demand')] if s == 768 else [(S26 + f'enu_nofix_slots{s}', 'demand')]),
                                  ('Host-path fixes only', [(S26 + f'lru_fix_slots{s}', 'demand')]),
                                  ('Both', full)]):
        point('alone', f'{s:,} slots', i, c, ref=orig, xlabel=lab)
    enu = [(S26 + f'enu_nofix_slots{s}', 'demand'), ('step10_eviction/enu_slots768', 'demand')] if s == 768 else [(S26 + f'enu_nofix_slots{s}', 'demand')]
    for i, (lab, c) in enumerate([('Group fast path only', [(S26 + f'enu_fast_slots{s}', 'demand')]), ('Asynchronous index copy only', [(S26 + f'enu_async_slots{s}', 'demand')]), ('Both host-path fixes', full)]):
        point('hostfix', f'{s:,} slots', i, c, ref=enu, xlabel=lab)

# ---- 2. cache size sweep ------------------------------------------------------------------------------------------
old_orig = {64: 'step4_capacity/proto_slots64', 768: 'step6_midband/slots768', 992: 'step4_capacity/proto_slots992', 1984: 'step5_paged/paged_2x992', 2976: 'step5_paged/paged_3x992'}
old_enu = {64: 'step12_combined/all_slots64_fixed', 512: 'step15_next_runtime/next_slots512', 768: 'step15_next_runtime/next_slots768', 992: 'step15_next_runtime/next_slots992',
           1984: 'step12_combined/all_slots1984', 2976: 'step12_combined/all_slots2976', 3968: 'step24_prefetch/fast_slots3968'}
for s in (64, 256, 512, 768, 992, 1488, 1984, 2976, 3968):
    o = [(S26 + f'orig_slots{s}', 'demand')] + ([(old_orig[s], 'demand')] if s in old_orig else [])
    # a rerun (suffix _r2) replaces a run that had host stalls; both folders are kept
    stack = [S26 + f'stack_slots{s}_r2', S26 + f'stack_slots{s}']
    d = [(r, 'demand') for r in stack] + ([(old_enu[s], 'demand')] if s in old_enu else [])
    alt = lambda mode: [(r, mode) for r in stack] + ([(old_enu[s], mode)] if s in old_enu else [])
    point('slots', 'Original runtime', s, o, ref=d)
    point('slots', 'Original runtime + default MLP prefetch', s, [(S26 + f'orig_slots{s}', 'new_mlp')] + ([(old_orig[s], 'new_mlp')] if s in old_orig else []), ref=o)
    point('slots', 'Eviction rule + host-path fixes', s, d, ref=o)
    point('slots', '+ next-pass head for eviction', s, alt('next_ridge'), ref=d)
    point('slots', '+ both heads', s, [(r, m) for r in stack for m in (DUALG, DUAL)], ref=d)
    # the stack against the original runtime at the same cache size
    point('vsorig', 'Original runtime + default MLP prefetch', s, [(S26 + f'orig_slots{s}', 'new_mlp')], ref=o)
    point('vsorig', 'Eviction rule + host-path fixes', s, d, ref=o)
    point('vsorig', '+ next-pass head for eviction', s, alt('next_ridge'), ref=o)
    point('vsorig', '+ both heads', s, [(r, DUALG) for r in stack], ref=o)
    # gain of each idea against demand loading in the same run
    point('gain', 'Default prefetch (budget 8)', s, alt('new_mlp'), ref=d)
    point('gain', 'Link-aware prefetch', s, [(r, GATE) for r in stack], ref=d)
    point('gain', 'Next-pass head for eviction', s, alt('next_ridge'), ref=d)
    point('gain', 'Both heads', s, [(r, DUALG) for r in stack], ref=d)

# ---- 2b. next-pass head scored on the GPU instead of the CPU (step28_headcost; same policy, same loads) -----------
def host_ms(rid, mode, prompts):
    """Mean time per pass that is not expert copying (latency minus 0.7045 ms per load, per pass)."""
    return st.mean((r['latency_ms'] - 0.7045 * r['loads']) / r['passes'] for p, r in runs[rid][mode].items() if p in prompts)
for s in (768, 1984, 2976):
    for where, rid in (('CPU', S26 + f'stack_slots{s}'), ('GPU', f'step28_headcost/headgpu_slots{s}')):
        for lab, mode in (('Next-pass head', 'next_ridge'), ('Both heads, next-pass head', DUALG)):
            row = point('headgpu', f'{lab} on the {where}', s, [(rid, mode)], ref=[(rid, 'demand')], xlabel=f'{s:,}')
            if mode == DUALG and where == 'GPU':      # the full stack with the GPU-scored head against the original runtime
                point('headgpuorig', 'Both heads, next-pass head on the GPU', s, [(rid, mode)], ref=[(S26 + f'orig_slots{s}', 'demand')], xlabel=f'{s:,}')
            if row and mode == 'next_ridge':          # with prefetch, copies move into idle time and the difference means something else
                common = set(runs[rid][mode]) & set(runs[rid]['demand'])
                row['head_ms'] = round(host_ms(rid, mode, common) - host_ms(rid, 'demand', common), 1)

# ---- 2c. MLP head scored on the GPU as well (step28_headcost/mlpgpu_*): one table row per cache size ----------------
for s in (768, 1984, 2976):
    cpu, nxt, allgpu = S26 + f'stack_slots{s}', f'step28_headcost/headgpu_slots{s}', f'step28_headcost/mlpgpu_slots{s}'
    wide = dict(key=slug('mlpgputab', s), fig='mlpgputab', series=f'{s:,} slots', x=s, xlabel=f'{s:,}', slots=s)
    for field, lab, rid, mode in (('pf_cpu', 'Link-aware prefetch, MLP head on the CPU', cpu, GATE), ('pf_gpu', 'Link-aware prefetch, MLP head on the GPU', allgpu, GATE),
                                  ('both_cpu', 'Both heads on the CPU', cpu, DUALG), ('both_next', 'Both heads, next-pass head on the GPU', nxt, DUALG),
                                  ('both_all', 'Both heads on the GPU', allgpu, DUALG)):
        r = point('mlpgpu', lab, s, [(rid, mode)], ref=[(rid, 'demand')], xlabel=f'{s:,}')
        wide[field] = r['ratio'] if r else ''
        if r and field == 'both_all': wide['both_all_loads'] = r['loads']
        if r and field == 'both_cpu': wide['both_cpu_loads'] = r['loads']
    rows.append(wide)

# ---- 2d. ceilings with perfect knowledge (step29_bothoracle, worktree 7): each row against no head in its own run ----
# Rows marked "separate run" come from step28_headcost (same prompts, same settings, heads scored on the GPU).
for s in (768, 1984):
    rid = f'step29_bothoracle/both_slots{s}'
    CEIL = [('No head (eviction rule and host-path fixes)', rid, 'demand'),
            ('Link-aware prefetch with the MLP head (separate run)', f'step28_headcost/mlpgpu_slots{s}', GATE),
            ('Perfect prefetch, history-based eviction', rid, 'oraclex:32:0.5:1'),
            ('Next-pass head for eviction (separate run)', f'step28_headcost/headgpu_slots{s}', 'next_ridge'),
            ('Perfect next-pass eviction, no prefetch', rid, 'oraclexn:0'),
            ('Both heads', rid, DUALG),
            ('Perfect prefetch and perfect next-pass eviction', rid, 'oraclexn:32:0.5:1'),
            ('Both heads, eviction also reads this pass\'s scores', rid, 'dual+g:16:0.85:1::200'),
            ('Both perfect, eviction also told this pass\'s experts', rid, 'oraclexn+g:32:0.5:1')]
    got = {}
    for i, (lab, run, mode) in enumerate(CEIL):
        r = point(f'ceiling{s}', lab, i, [(run, mode)], ref=[(run, 'demand')])
        if r: got[i] = r['ratio']
    # share of the perfect-knowledge gain that the heads reach, per decision
    for lab, head, perfect in (('Prefetch', 1, 2), ('Eviction', 3, 4), ('Both', 5, 6)):
        if head in got and perfect in got and got[perfect] < 1:
            rows.append(dict(key=slug('capture', lab, s), fig='capture', series=lab, x=s, xlabel=f'{s:,}', slots=s,
                             head_ratio=got[head], perfect_ratio=got[perfect], share=round(100 * (1 - got[head]) / (1 - got[perfect]))))

# ---- 3. prefetch settings at 768 slots ----------------------------------------------------------------------------
T = S26 + 'threshold_slots768'
for p, logit in ((0.95, '2.944'), (0.9, '2.197'), (0.8, '1.386'), (0.7, '0.85'), (0.6, '0.405'), (0.5, '0'), (0.3, '-0.847'), (0.1, '-2.197')):
    c = [(T, f'new_mlp:16:{logit}:1')] + ([('step24_prefetch/rate2_slots768', RATE)] if p == 0.7 else [])
    point('threshold', 'MLP head, one prefetch per layer step', p, c, ref=[(c[0][0], 'demand'), ('step24_prefetch/rate2_slots768', 'demand')] if first(c[:1]) else [('step24_prefetch/rate2_slots768', 'demand')])
R = S26 + 'rate_slots768'
for i, (lab, mode, omode) in enumerate([('1', 'new_mlp:16:0.85:1', 'oraclex:32:0.5:1'), ('2', 'new_mlp:16:0.85:2', 'oraclex:32:0.5:2'), ('3', 'new_mlp:16:0.85:3', None), ('4', 'new_mlp:16:0.85:4', 'oraclex:32:0.5:4'),
                                        ('8', 'new_mlp:16:0.85:8', None), ('No limit', 'new_mlp:16:0.85', 'oraclex')]):
    point('rate', 'MLP head (probability at least 0.7)', i, [(R, mode)], ref=[(R, 'demand')], xlabel=lab)
    if omode: point('rate', 'Exact oracle', i, [(R, omode)], ref=[(R, 'demand')], xlabel=lab)
if not first([(R, 'demand')]):                          # before the sweep exists: the points measured earlier
    O = 'step24_prefetch/rate2_slots768'
    point('rate', 'MLP head (probability at least 0.7)', 0, [(O, RATE)], ref=[(O, 'demand')], xlabel='1')
    point('rate', 'Exact oracle', 0, [(O, 'oraclex:32:0.5:1')], ref=[(O, 'demand')], xlabel='1')
    point('rate', 'Exact oracle', 5, [(O, 'oraclex')], ref=[(O, 'demand')], xlabel='No limit')
Bn = S26 + 'budget_slots768'
for b in (1, 2, 4, 8, 12, 16):
    old = 'step17_budget/budget_slots768' if b in (2, 4, 8) else 'step17_budget/budget_slots768_wide'
    for head, lab in (('new_mlp', 'MLP head'), ('oracle', 'Oracle ranking')):
        c = [(Bn, f'{head}:{b}'), (old, head if b == 8 else f'{head}:{b}')]
        h = first(c)
        if h: point('budget', lab, b, [h], ref=[(h[0], 'demand')])
for k in (1, 2, 4, 8):
    run = S26 + f'lookahead{k}_slots768'
    if k == 4:
        point('lookahead', 'Link-aware prefetch', k, [(R, RATE), ('step24_prefetch/rate2_slots768', RATE)], ref=[(R, 'demand'), ('step24_prefetch/rate2_slots768', 'demand')])
        point('lookahead', 'Default prefetch (budget 8)', k, [(Bn, 'new_mlp:8'), ('step17_budget/budget_slots768', 'new_mlp')], ref=[(Bn, 'demand'), ('step17_budget/budget_slots768', 'demand')])
    else:
        point('lookahead', 'Link-aware prefetch', k, [(run, RATE)], ref=[(run, 'demand')])
        point('lookahead', 'Default prefetch (budget 8)', k, [(run, 'new_mlp')], ref=[(run, 'demand')])

# ---- 4. eviction decay and speculation depth ----------------------------------------------------------------------
d09 = [(S26 + 'stack_slots768', 'demand'), ('step17_budget/budget_slots768', 'demand')]
for dec in ('0.5', '0.7', '0.8', '0.9', '0.95', '1.0'):
    point('decay', 'Expected-next-use eviction', float(dec), d09 if dec == '0.9' else [(S26 + f'decay{dec}_slots768', 'demand')], ref=d09, xlabel=dec)
depth2 = {768: d09, 992: [(S26 + 'stack_slots992', 'demand'), ('step15_next_runtime/next_slots992', 'demand')],
          1984: [(S26 + 'stack_slots1984', 'demand'), ('step12_combined/all_slots1984', 'demand')], 2976: [(S26 + 'stack_slots2976', 'demand'), ('step12_combined/all_slots2976', 'demand')]}
for s in (768, 992, 1984, 2976):
    for g in (0, 1, 2, 3):
        c = depth2[s] if g == 2 else [(f'step21_gamma/gamma{g}_slots{s}', 'demand'), (S26 + f'gamma{g}_slots{s}', 'demand')]
        point('depth', f'{s:,} slots', g, c, ref=depth2[s], xlabel='None' if g == 0 else str(g))

# ---- 5. warm cache (kept across requests) at 2,976 slots -----------------------------------------------------------
W = 'step12_combined/allwarm_slots2976'
if W in warm:
    for i, (lab, state) in enumerate((('Cold cache', 'cold'), ('Cache kept across requests', 'warm'))):
        src = runs['step12_combined/all_slots2976']['demand'] if state == 'cold' else {p: v for p, v in warm[W]['demand'].items()}
        lat = st.mean(st.mean(x['latency_ms'] for x in v) if isinstance(v, list) else v['latency_ms'] for v in src.values())
        ld = st.mean(st.mean(x['mandatory'] for x in v) if isinstance(v, list) else v['mandatory'] for v in src.values())
        tt = st.mean(st.mean(x['ttft_ms'] for x in v) if isinstance(v, list) else v['ttft_ms'] for v in src.values())
        us = st.mean(uses[(p, 2, False)] for p in src)
        rows.append(dict(key=slug('warm', lab), fig='warm', series=lab, x=i, xlabel=lab, n=len(src), latency_s=round(lat / 1000, 3), ttft_s=round(tt / 1000, 3), loads=round(ld), demand_loads=round(ld),
                         hit_rate=round(100 * (1 - ld / us), 2), slots=2976, run=f"{'step12_combined/all_slots2976' if state == 'cold' else W} [demand]"))

# ---- 6. offline results (no GPU) ----------------------------------------------------------------------------------
def off(fig, series, x, xlabel, run, **m): rows.append(dict(key=slug(fig, series, x), fig=fig, series=series, x=x, xlabel=str(xlabel), run=run, **m))
pc = json.load(open(root / 'step25_combiner/prefetch_combiner.json'))['groups']['validation|gap >= 2 (all not used in previous pass)']
for name, lab in (('MLP alone', 'MLP head (draft features)'), ('MLP + use rate', 'MLP head + use rate'), ('use rate alone', 'Use rate alone (no draft features)')):
    for c in pc['predictors'][name]:
        if c['prefetched_per_pass'] > 0:
            off('pr', lab, c['threshold'], c['threshold'], 'step25_combiner/prefetch_combiner.json', recall=round(100 * c['recall'], 1), precision=round(100 * c['precision'], 1), picked=round(c['prefetched_per_pass'], 1), needed=round(pc['needed_per_pass'], 1))
np_ = json.load(open(root / 'step14_next_pass/next_pass_predictability.json')); nd = json.load(open(root / 'step14_next_pass/next_pass_predictability_nodraft.json'))
for i, (lab, v) in enumerate((('Used in the previous pass', np_['recall@16 prev']), ('Decayed use rate', np_['recall@16 rate']), ('Used in this pass', np_['recall@16 now']),
                              ('History terms combined, no draft features', nd['recall@16 combined']), ('Ridge head on draft features', np_['recall@16 draft']), ('Draft head + history combined', np_['recall@16 combined']))):
    off('nextrecall', lab, i, lab, 'step14_next_pass/next_pass_predictability*.json', recall=round(100 * v, 1))
sim = json.load(open(root / 'step7_offline/eviction_rules_validation.json'))['rows']
for r in sim:
    lab = {'lru': 'LRU', 'enu/g0.9': 'Expected-next-use'}.get(r['policy'])
    if lab: off('simslots', lab, r['slots'], r['slots'], 'step7_offline/eviction_rules_validation.json', hit_rate=round(100 * (1 - r['miss_ratio']), 1), loads_per_pass=round(r['loads_per_pass'], 1))
hz = json.load(open(root / 'step7_offline/eviction_horizon_validation.json'))['rows'] + json.load(open(root / 'step7_offline/eviction_next_pass_validation.json'))['rows']
tab = {(r['slots'], r['policy']): r['loads_per_pass'] for r in hz}
for s in (512, 768, 992, 1984):
    for i, (lab, pol) in enumerate((('LRU', 'lru'), ('Expected-next-use (history only)', 'enu/g0.9'), ('Next pass known exactly', 'enu+horizon2/g0.9'), ('Next 4 passes known', 'enu+horizon5/g0.9'), ('Next 29 passes known', 'enu+horizon30/g0.9'))):
        off('foresight', f'{s:,} slots', i, lab, 'step7_offline/eviction_horizon_validation.json', loads_per_pass=round(tab[(s, pol)], 1), slots=s)
for src in ('step24_prefetch/linklog_summary.json', 'step20_linkidle/linklog_summary.json'):
    for k, v in json.load(open(root / src)).items():
        run, mode = k.split('|')
        lab = {('link_rate_slots768', 'demand'): 'No prefetch', ('link_slots768', 'new_mlp'): 'Default prefetch (budget 8)', ('link_rate_slots768', 'new_mlp:16:0.85:1'): 'Link-aware prefetch (MLP)',
               ('link_rate_slots768', 'oraclex:32:0.5:1'): 'Link-aware prefetch (exact oracle)', ('link_slots2976', 'demand'): 'No prefetch, 2,976 slots', ('link_slots3968', 'demand'): 'No prefetch, 3,968 slots'}.get((run, mode))
        if lab:
            rank = ['No prefetch', 'Default prefetch (budget 8)', 'Link-aware prefetch (MLP)', 'Link-aware prefetch (exact oracle)', 'No prefetch, 2,976 slots', 'No prefetch, 3,968 slots'].index(lab)
            for j, (part, val) in enumerate((('Link busy copying', v['busy']), ('Idle between layers', v['idle_layer']), ('Idle between passes', v['idle_pass']), ('Idle within a layer', v['idle_within']))):
                off('link', part, rank, lab, src, ms=round(val, 1), pass_ms=round(v['pass_ms'], 1), order=j)

cols = []
for r in rows:
    for k in r:
        if k not in cols: cols.append(k)
rows = [{c: (None if r.get(c, '') == '' else r[c]) for c in cols} for r in rows]
assert len({r['key'] for r in rows}) == len(rows), 'duplicate keys'
meta = [dict(label='build_data.py', value=open(__file__).read(), type='code', lang='python'),
        dict(label='Input', value='measured.jsonl of every run folder under experiments/bottleneck_20261123T011513Z (via collect.py), plus the offline result files of steps 7, 14, 20, 24 and 25'),
        dict(label='Requests', value=f"{len(req)} measured 96-token requests in {len(by_run)} runs; {sum(stalled.values())} dropped as host stalls")]
json.dump(dict(rows=rows, meta=meta), open(G / 'figures.json', 'w'), indent=0)
with open(G / 'figures.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows([{c: ('' if v is None else v) for c, v in r.items()} for r in rows])
figs = defaultdict(int)
for r in rows: figs[r['fig']] += 1
print(len(rows), 'points:', dict(figs)); print('stalled requests dropped:', dict(stalled))
