"""Table behind the page "Original runtime: MLP head against no head", version 2 (CPU only).
usage: build.py ROOT            (ROOT = experiments/bottleneck_20261123T011513Z)

Cache size is reported as "loaded": the share of the model's 6,144 experts that fit on the GPU at once
(loaded % = 100 x cache slots / 6,144).

Inputs
  step35_loaded_page/all_requests.csv       one line per measured request (step30_graphs/collect.py)
  step35_loaded_page/timeline_requests.csv  one line per timeline request, timeline_passes.csv one line per pass
                                            (step34_loaded_space/analyze_timeline.py); optional
Configurations, all on the ORIGINAL runtime (default eviction, original host path, default prefetch policy):
  No head   mode 'demand'     Oracle, same policy   mode 'oracle' (the midterm's Oracle-K8: exact routing in place of a head)
  MLP head  mode 'new_mlp'    (top 8 per layer, next 4 layers)
Per loaded size the run step34_loaded_space/loaded_slots<N> is used when it is complete, otherwise
step26_sweeps/orig_slots<N> (no oracle there). Ten benchmark prompts, 96 output tokens, cold cache, one repetition.
A measured request is dropped if its time per pass outside copying is 40 ms above the run's lower quartile (host stall).

Figures (column 'fig')
  orig      latency, ratio to no head (mean over prompts of the per-prompt ratio; lo / hi = extreme prompts), hit rate
  mix       copies per request by type, from the counters of the measured requests (GiB = copies x 9,437,184 B / 2^30)
  ltable    one row per loaded size: latency, ratio, hit rate;  ctable: copies by type
  budget    prefetch budget 1 to 16 per layer at two loaded sizes (step32_original_tradeoff), MLP head and oracle
  badshare  latency ratio against the share of prefetches that were never used (loaded sizes and budgets)
  time      request time split into base, stall (three parts), predictor, management        [timeline requests]
  hide      copy time per request by type, hidden behind computation or exposed in a stall   [timeline requests]
  hidepct   hidden copy time as a share of unstalled (compute) time                          [timeline requests]
  pass      per verification pass: GiB by type and hidden / exposed, GiB per second, share of compute time
  ttable    timeline numbers per loaded size and configuration
"""
import csv, json, re, statistics as st, sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1]); G = Path(__file__).resolve().parent
COPY_MS = 0.7045; SLOT_BYTES = 9437184; GIB = 2 ** 30; EXPERTS = 6144
LABEL = {'demand': 'No head', 'new_mlp': 'MLP head', 'oracle': 'Oracle, same policy'}
slug = lambda *parts: '.'.join(re.sub('[^a-z0-9]+', '-', str(p).lower()).strip('-') for p in parts)
pct = lambda slots: round(100 * slots / EXPERTS, 2)
plab = lambda slots: (f'{100 * slots / EXPERTS:.2f}%' if slots < 62 else f'{100 * slots / EXPERTS:.1f}%')
gib = lambda copies: round(copies * SLOT_BYTES / GIB, 2)
rows = []; notes = {}


def load_measured():
    req = [r for r in csv.DictReader(open(G / 'all_requests.csv')) if r['tokens'] == '96' and r['cache_state'] == 'cold']
    for r in req:
        for k in ('latency_ms', 'ttft_ms'): r[k] = float(r[k])
        for k in ('loads', 'hits', 'mandatory', 'speculative', 'unused', 'passes', 'slots'): r[k] = int(r[k])
    by_run = defaultdict(list)
    for r in req: by_run[(r['step'], r['run'])].append(r)
    kept = {}; dropped = defaultdict(int)
    for key, rs in by_run.items():
        other = sorted((r['latency_ms'] - COPY_MS * r['loads']) / r['passes'] for r in rs); base = other[len(other) // 4]
        modes = defaultdict(dict)
        for r in rs:
            if r['slots'] >= 24 and (r['latency_ms'] - COPY_MS * r['loads']) / r['passes'] > base + 40: dropped[key] += 1; continue   # below 24 slots a layer runs in several rounds: no filter
            modes[r['mode']][r['prompt']] = r
        kept[key] = modes
    return kept, dropped


def measures(d, none, common):
    m = lambda f: st.mean(f(d[p]) for p in common)
    uses = {p: none[p]['hits'] + none[p]['loads'] for p in common}
    q = [d[p]['latency_ms'] / none[p]['latency_ms'] for p in common]
    spec, unused = m(lambda r: r['speculative']), m(lambda r: r['unused'])
    return dict(n=len(common), latency_s=round(m(lambda r: r['latency_ms']) / 1000, 3), ttft_s=round(m(lambda r: r['ttft_ms']) / 1000, 3),
                copies=round(m(lambda r: r['loads'])), demand_copies=round(m(lambda r: r['mandatory'])), prefetched=round(spec), unused=round(unused),
                good=round(spec - unused), bad_pct=round(100 * unused / spec, 1) if spec else '', passes=round(m(lambda r: r['passes']), 1),
                hit_rate=round(100 * st.mean(1 - d[p]['mandatory'] / uses[p] for p in common), 1),
                ratio=round(st.mean(q), 4), ratio_lo=round(min(q), 4), ratio_hi=round(max(q), 4), faster=f'{sum(v < 1 for v in q)}/{len(common)}')


kept, dropped = load_measured()
sizes = {}
for (step, run), modes in kept.items():
    m = re.fullmatch(r'(orig|loaded)_slots(\d+)', run)
    if not m or step not in ('step26_sweeps', 'step34_loaded_space') or 'demand' not in modes or 'new_mlp' not in modes: continue
    s = int(m.group(2)); new = step == 'step34_loaded_space'
    if new and len(modes.get('oracle', {})) < 8: continue
    if s not in sizes or new: sizes[s] = (step, run, modes)
replicate = {}
for (step, run), modes in kept.items():
    m = re.fullmatch(r'orig_slots(\d+)', run)
    if m and step == 'step26_sweeps' and int(m.group(1)) in sizes and sizes[int(m.group(1))][0] == 'step34_loaded_space': replicate[int(m.group(1))] = modes

table = {}
for s in sorted(sizes):
    step, run, modes = sizes[s]; none = modes['demand']
    common = sorted(set.intersection(*(set(modes[k]) for k in LABEL if k in modes))); assert len(common) >= 8, (s, len(common))
    x, xl = pct(s), plab(s); t = table[s] = {}
    for mode, label in LABEL.items():
        if mode not in modes: continue
        a = t[mode] = measures(modes[mode], none, common)
        rows.append(dict(key=slug('orig', label, s), fig='orig', series=label, x=x, xlabel=xl, slots=s, cache_gib=gib(s), run=f'{step}/{run} [{mode}]', **a))
        for i, (typ, v) in enumerate((('Demand copies', a['demand_copies']), ('Prefetched and used', a['good']), ('Prefetched, never used', a['unused']))):
            rows.append(dict(key=slug('mix', label, typ, s), fig='mix', panel=label, series=typ, order=i, x=x, xlabel=xl, slots=s, value=gib(v), copies=v, run=f'{step}/{run} [{mode}]'))
    a, b, o = t['demand'], t['new_mlp'], t.get('oracle')
    rows.append(dict(key=slug('ltable', s), fig='ltable', series=xl, x=x, xlabel=xl, slots=s, cache_gib=gib(s), run=f'{step}/{run}', lat_none=a['latency_s'], lat_mlp=b['latency_s'],
                     ratio=b['ratio'], faster=b['faster'], hit_none=a['hit_rate'], hit_mlp=b['hit_rate'], ttft_none=a['ttft_s'], ttft_mlp=b['ttft_s'],
                     lat_oracle=o['latency_s'] if o else '', ratio_oracle=o['ratio'] if o else '', hit_oracle=o['hit_rate'] if o else ''))
    d_copies = b['copies'] - a['copies']; copy_s = round(COPY_MS * d_copies / 1000, 2); d_lat = round(b['latency_s'] - a['latency_s'], 2)
    rows.append(dict(key=slug('ctable', s), fig='ctable', series=xl, x=x, xlabel=xl, slots=s, run=f'{step}/{run}', copies_none=a['copies'], copies_mlp=b['copies'],
                     demand_mlp=b['demand_copies'], good_mlp=b['good'], unused=b['unused'], bad_pct=b['bad_pct'], d_copies=d_copies, copy_s=copy_s, d_latency_s=d_lat,
                     hidden_s=round(copy_s - d_lat, 2), copies_oracle=o['copies'] if o else '', good_oracle=o['good'] if o else '', unused_oracle=o['unused'] if o else ''))
    if s >= 64: rows.append(dict(key=slug('badshare', 'mlp-loaded', s), fig='badshare', series='MLP head, budget 8, each loaded size', x=b['bad_pct'], xlabel=xl, slots=s, ratio=b['ratio'],
                     ratio_lo=b['ratio_lo'], ratio_hi=b['ratio_hi'], faster=b['faster'], n=b['n'], run=f'{step}/{run}'))
    if s in replicate:
        rm = replicate[s]; pc = sorted(set(rm['demand']) & set(rm['new_mlp']))
        ra, rb = measures(rm['demand'], rm['demand'], pc), measures(rm['new_mlp'], rm['demand'], pc)
        rows.append(dict(key=slug('repeat', s), fig='repeat', series=xl, x=x, xlabel=xl, slots=s, lat_none=a['latency_s'], lat_none_first=ra['latency_s'], lat_mlp=b['latency_s'],
                         lat_mlp_first=rb['latency_s'], ratio=b['ratio'], ratio_first=rb['ratio'], copies_none=a['copies'], copies_none_first=ra['copies'], run=f'step26_sweeps/orig_slots{s}'))

# ridge head (step34_loaded_space/ridge_slots<N>: no head and the current ridge head in one run; the ratio is against that run's no head)
RIDGE = 'Ridge head'; ridge_table = {}
for (step, run), modes in sorted(kept.items()):
    m = re.fullmatch(r'ridge_slots(\d+)', run)
    if step != 'step34_loaded_space' or not m or 'new_ridge' not in modes or 'demand' not in modes: continue
    s = int(m.group(1)); none = modes['demand']; common = sorted(set(none) & set(modes['new_ridge']))
    if len(common) < 8: continue
    x, xl = pct(s), plab(s); a = ridge_table[s] = measures(modes['new_ridge'], none, common); own = measures(none, none, common)
    rows.append(dict(key=slug('orig', RIDGE, s), fig='orig', series=RIDGE, x=x, xlabel=xl, slots=s, cache_gib=gib(s), run=f'{step}/{run} [new_ridge]', **a))
    for i, (typ, v) in enumerate((('Demand copies', a['demand_copies']), ('Prefetched and used', a['good']), ('Prefetched, never used', a['unused']))):
        rows.append(dict(key=slug('mix', RIDGE, typ, s), fig='mix', panel=RIDGE, series=typ, order=i, x=x, xlabel=xl, slots=s, value=gib(v), copies=v, run=f'{step}/{run} [new_ridge]'))
    b = table.get(s, {}).get('new_mlp'); o = table.get(s, {}).get('oracle')
    rows.append(dict(key=slug('heads', s), fig='heads', series=xl, x=x, xlabel=xl, slots=s, run=f'{step}/{run}', lat_none_ridge_run=own['latency_s'], lat_ridge=a['latency_s'], ratio_ridge=a['ratio'],
                     faster_ridge=a['faster'], bad_ridge=a['bad_pct'], hit_ridge=a['hit_rate'], prefetched_ridge=a['prefetched'], copies_ridge=a['copies'],
                     lat_none=table[s]['demand']['latency_s'] if s in table else '', ratio_mlp=b['ratio'] if b else '', faster_mlp=b['faster'] if b else '', bad_mlp=b['bad_pct'] if b else '',
                     hit_mlp=b['hit_rate'] if b else '', prefetched_mlp=b['prefetched'] if b else '', copies_mlp=b['copies'] if b else '', ratio_oracle=o['ratio'] if o else '',
                     d_ratio=round(a['ratio'] - b['ratio'], 4) if b else ''))

# prefetch budget sweep
for (step, run), modes in sorted(kept.items()):
    m = re.fullmatch(r'budget_slots(\d+)', run)
    if step != 'step32_original_tradeoff' or not m: continue
    s = int(m.group(1)); none = modes['demand']
    common = sorted(set.intersection(*(set(v) for v in modes.values()))); assert len(common) >= 8
    for mode in modes:
        if ':' not in mode: continue
        head, budget = mode.split(':'); a = measures(modes[mode], none, common)
        series = f"{'MLP head' if head == 'new_mlp' else 'Oracle'}, {plab(s)} loaded"
        rows.append(dict(key=slug('budget', head, s, budget), fig='budget', series=series, x=int(budget), xlabel=budget, slots=s, run=f'{step}/{run} [{mode}]', **a))
        if head == 'new_mlp':
            rows.append(dict(key=slug('badshare', 'budget', s, budget), fig='badshare', series=f'MLP head, {plab(s)} loaded, budgets 1 to 16', x=a['bad_pct'], xlabel=f'budget {budget}', slots=s,
                             ratio=a['ratio'], ratio_lo=a['ratio_lo'], ratio_hi=a['ratio_hi'], faster=a['faster'], n=a['n'], run=f'{step}/{run} [{mode}]'))
    rows.append(dict(key=slug('budget', 'none', s), fig='budgetref', series=plab(s), x=pct(s), xlabel=plab(s), slots=s, **measures(none, none, common)))

# timeline requests
num = lambda v: float(v) if v not in ('', None) else None
TYPES3 = ('demand', 'good', 'bad')
ACC = ('pass_ms', 'unstalled_ms', 'stall_ms', 'mgmt_ms') + tuple(f'{side}_{k}_ms' for side in ('exposed', 'hidden', 'hidmgmt') for k in TYPES3)
# seven states of a copy: (name, function of a dict of summed milliseconds)
KINDS = [('Demand, exposed', lambda d: d['exposed_demand_ms'] + d['hidden_demand_ms']),
         ('Good prefetch, exposed', lambda d: d['exposed_good_ms']), ('Good prefetch, hidden behind dispatch', lambda d: d['hidmgmt_good_ms']),
         ('Good prefetch, hidden behind computation', lambda d: d['hidden_good_ms'] - d['hidmgmt_good_ms']),
         ('Bad prefetch, exposed', lambda d: d['exposed_bad_ms']), ('Bad prefetch, hidden behind dispatch', lambda d: d['hidmgmt_bad_ms']),
         ('Bad prefetch, hidden behind computation', lambda d: d['hidden_bad_ms'] - d['hidmgmt_bad_ms'])]
COMPUTE = lambda d: d['unstalled_ms'] - d['mgmt_ms']          # time outside stalls and outside host cache work
tot = lambda r, ks: sum(num(r[k]) for k in ks)
C_NEED = ['exposed_demand_ms', 'hidden_demand_ms', 'exposed_good_ms', 'hidden_good_ms']; C_BAD = ['exposed_bad_ms', 'hidden_bad_ms']
HID = ['hidden_demand_ms', 'hidden_good_ms', 'hidden_bad_ms']; HIDM = ['hidmgmt_demand_ms', 'hidmgmt_good_ms', 'hidmgmt_bad_ms']
COMP = [('Change in needed copies', lambda r, q: tot(r, C_NEED) - tot(q, C_NEED)), ('Bad prefetch copies', lambda r, q: tot(r, C_BAD)),
        ('Copies hidden behind computation', lambda r, q: -((tot(r, HID) - tot(r, HIDM)) - (tot(q, HID) - tot(q, HIDM)))),
        ('Copies hidden behind dispatch', lambda r, q: -(tot(r, HIDM) - tot(q, HIDM))),
        ('Prefetch dispatch and cache management', lambda r, q: num(r['management_ms']) - num(q['management_ms'])),
        ('Predictor', lambda r, q: num(r['predictor_ms']) - num(q['predictor_ms'])),
        ('Other time outside stalls', lambda r, q: num(r['base_ms']) - num(q['base_ms']) + num(r['stall_idle_ms']) - num(q['stall_idle_ms']))]
ACC_KEYS = ('need_s', 'bad_s', 'hidden_s', 'hiddisp_s', 'mgmt_s', 'pred_s', 'other_s')


def read_timeline(folder, prefix):
    T = defaultdict(list); P = defaultdict(lambda: defaultdict(list))
    if not (folder / 'timeline_requests.csv').exists(): return T, P
    for r in csv.DictReader(open(folder / 'timeline_requests.csv')):
        if r['kept'] == '1' and r['run'].startswith(prefix) and r['tokens'] == '96': T[(int(r['slots']), r['mode'])].append(r)
    for r in csv.DictReader(open(folder / 'timeline_passes.csv')):
        if r['kept'] == '1' and r['run'].startswith(prefix) and r['tokens'] == '96': P[(int(r['slots']), r['mode'])][int(r['passno'])].append(r)
    return T, P


def timeline_rows(rs, passes, ref, pre, panel, label, x, xl, s, run, extra=None):
    """Rows of one configuration at one point of an axis (loaded size or prefetch budget). rs: its timeline requests,
    passes: its per-pass rows, ref: the no-head requests of the same run, pre: prefix of the figure names."""
    extra = extra or {}; n = len(rs)
    m = lambda k: st.mean(num(r[k]) for r in rs)
    copy = m('copy_ms'); lat = m('latency_ms'); togib = lambda ms: ms / copy * SLOT_BYTES / GIB
    common = dict(panel=panel, x=x, xlabel=xl, slots=s, n=n, run=run, **extra)
    parts = [('Base: model computation', m('base_ms')), ('Stall: copying demand loads', m('exposed_demand_ms')), ('Stall: behind good prefetch copies', m('exposed_good_ms')),
             ('Stall: behind bad prefetch copies', m('exposed_bad_ms')), ('Stall: link idle, host submitting', m('stall_idle_ms')), ('Predictor', m('predictor_ms')),
             ('Prefetch dispatch and cache management', m('management_ms'))]
    for i, (name, ms) in enumerate(parts):
        rows.append(dict(key=slug(pre + 'time', panel, name, xl), fig=pre + 'time', series=name, order=i, value=round(ms / 1000, 3), share=round(100 * ms / lat, 2), **common))
    # per verification pass: decode passes only (pass 0 is the prompt pass), per prompt, then the mean over prompts
    dec = defaultdict(lambda: defaultdict(float))
    for p_, prs in passes.items():
        if p_ == 0: continue
        for r in prs:
            d = dec[r['prompt']]; d['passes'] += 1
            for k in ACC: d[k] += float(r[k])
    dm = lambda f: st.mean(f(d) for d in dec.values())
    per_pass = lambda f: dm(lambda d: f(d) / d['passes'])
    for i, (name, f) in enumerate(KINDS):
        rows.append(dict(key=slug(pre + 'hide', panel, name, xl), fig=pre + 'hide', series=name, order=i, value=round(togib(per_pass(f)), 4), copies=round(per_pass(f) / copy, 1),
                         ms=round(per_pass(f), 1), gib_s=round(togib(dm(lambda d: f(d) / d['pass_ms'])) * 1000, 3), pass_ms=round(per_pass(lambda d: d['pass_ms']), 1), **common))
        if 'computation' in name:
            rows.append(dict(key=slug(pre + 'hidepct', panel, name, xl), fig=pre + 'hidepct', series=name, order=i, value=round(100 * dm(lambda d: f(d) / COMPUTE(d)), 2),
                             ms=round(per_pass(f), 1), compute_ms=round(per_pass(COMPUTE), 1), **common))
    allcopy = sum(m(f'{side}_{k}_ms') for side in ('hidden', 'exposed') for k in TYPES3)
    hid_all = sum(m(k) for k in HID); hid_disp = sum(m(k) for k in HIDM); hid_comp = hid_all - hid_disp
    pre_copy = sum(m(f'{side}_{k}_ms') for side in ('hidden', 'exposed') for k in ('good', 'bad'))
    compute = m('base_ms') + m('predictor_ms') + m('mgmt_ranking_ms')
    link = dict(busy_pct=round(100 * allcopy / lat, 1), gib_pass=round(togib(per_pass(lambda d: sum(f(d) for _, f in KINDS))), 3), gib_s=round(togib(allcopy) / (lat / 1000), 2),
                compute_ms=round(per_pass(COMPUTE), 1), pass_ms=round(per_pass(lambda d: d['pass_ms']), 1), stall_pass_ms=round(per_pass(lambda d: d['stall_ms']), 1),
                mgmt_pass_ms=round(per_pass(lambda d: d['mgmt_ms']), 1), bad_pct=round(100 * m('n_bad') / (m('n_bad') + m('n_good')), 1) if m('n_good') else '',
                exposed_bad_s=round(m('exposed_bad_ms') / 1000, 3), bad_gib_pass=round(togib(per_pass(lambda d: d['exposed_bad_ms'] + d['hidden_bad_ms'])), 3))
    rows.append(dict(key=slug(pre + 'link', panel, xl), fig=pre + 'link', series=label, cache_gib=gib(s), **link, **common))
    ratio = ''
    pairs = [(r, ref[r['prompt']]) for r in rs if r['prompt'] in ref]
    if ref and len(pairs) >= 8: ratio = round(st.mean(num(r['latency_ms']) / num(q['latency_ms']) for r, q in pairs), 4)
    over = [num(r['latency_ms']) / num(r['measured_latency_ms']) - 1 for r in rs if r['measured_latency_ms']]
    trow = dict(key=slug(pre + 'ttable', panel, xl), fig=pre + 'ttable', series=f'{xl} · {panel}', latency_s=round(lat / 1000, 2), ratio=ratio,
                stall_s=round(m('stall_ms') / 1000, 2), stall_pct=round(100 * m('stall_ms') / lat, 1), base_s=round(m('base_ms') / 1000, 2), mgmt_s=round(m('management_ms') / 1000, 2),
                predictor_ms=round(m('predictor_ms'), 1), link_busy_pct=link['busy_pct'], gib_s=link['gib_s'], gib_pass=link['gib_pass'], bad_pct=link['bad_pct'],
                prefetches=round(m('n_good') + m('n_bad')), bad=round(m('n_bad')), demand=round(m('n_demand')),
                hidden_s=round(hid_all / 1000, 2), hidden_comp_s=round(hid_comp / 1000, 2), hidden_disp_s=round(hid_disp / 1000, 2),
                hidden_comp_pct=round(100 * hid_comp / pre_copy, 1) if pre_copy else '', hidden_disp_pct=round(100 * hid_disp / pre_copy, 1) if pre_copy else '',
                exposed_pre_pct=round(100 * (m('exposed_good_ms') + m('exposed_bad_ms')) / pre_copy, 1) if pre_copy else '',
                compute_used_pct=round(100 * hid_comp / compute, 1), exposed_bad_s=round(m('exposed_bad_ms') / 1000, 2),
                late_pct=round(100 * m('n_good_late') / m('n_good'), 1) if m('n_good') else '',
                lead_ms=round(st.mean(num(r['lead_median_ms']) for r in rs if r['lead_median_ms'] != ''), 1) if m('n_good') else '',
                reload_after_prefetch=round(m('reloads_after_prefetch_eviction')), mgmt_per_prefetch_ms=round(m('management_ms') / (m('n_good') + m('n_bad')), 3) if m('n_good') else '',
                between_ms=round(m('between_layers_ms') / m('layer_steps'), 3), between_busy_pct=round(100 * m('between_layers_busy_ms') / m('between_layers_ms'), 1),
                compute_step_ms=round(compute / m('layer_steps'), 3), dispatch_step_ms=round(m('mgmt_finish_ms') / m('layer_steps'), 3),
                overhead_pct=round(100 * st.mean(over), 2) if over else '', copy_ms=round(copy, 4), **common)
    rows.append(trow)
    # where the change against no head comes from, paired per prompt (timeline requests of both)
    if ref and rs[0]['mode'] != 'demand' and len(pairs) >= 8:
        vals = [st.mean(f(r, q) for r, q in pairs) / 1000 for _, f in COMP]; net = st.mean(num(r['latency_ms']) - num(q['latency_ms']) for r, q in pairs) / 1000
        assert abs(sum(vals) - net) < 0.02, (panel, xl, sum(vals), net)
        for i, ((name, _), v) in enumerate(zip(COMP, vals)):
            rows.append(dict(key=slug(pre + 'account', panel, name, xl), fig=pre + 'account', series=name, order=i, value=round(v, 3), net=round(net, 3), **dict(common, n=len(pairs))))
        rows.append(dict(key=slug(pre + 'atable', panel, xl), fig=pre + 'atable', series=f'{xl} · {panel}', net_s=round(net, 2), ratio=ratio,
                         **{k: round(v, 2) for k, v in zip(ACC_KEYS, vals)}, **dict(common, n=len(pairs))))
    return trow


T, P = read_timeline(G, 'loaded_slots')
tsum = {}
for (s, mode), rs in sorted(T.items()):
    if mode not in LABEL: continue
    label = LABEL[mode]; x, xl = pct(s), plab(s); run = f'step34_loaded_space/loaded_slots{s} [{mode}, timeline]'
    ref = {r['prompt']: r for r in T.get((s, 'demand'), [])}
    tsum[(s, mode)] = timeline_rows(rs, P[(s, mode)], ref, '', label, label, x, xl, s, run)
    copy = st.mean(num(r['copy_ms']) for r in rs)
    # one request pass by pass (decode passes 1..; pass 0 is the prompt pass), means over the prompts that reach the pass
    for p, prs in sorted(P[(s, mode)].items()):
        if p == 0 or len(prs) < max(5, len(rs) - 2) or p > 60: continue
        acc = {k: st.mean(float(r[k]) for r in prs) for k in ACC}
        for i, (name, f) in enumerate(KINDS):
            ms = f(acc)
            rows.append(dict(key=slug('pass', label, s, p, name), fig='pass', panel=f'{label} · {xl}', series=name, order=i, x=p, xlabel=str(p), slots=s, n=len(prs),
                             value=round(ms / copy * SLOT_BYTES / GIB, 4), gib_s=round(ms / copy * SLOT_BYTES / GIB / (acc['pass_ms'] / 1000), 3),
                             pct_compute=round(100 * ms / COMPUTE(acc), 2) if 'computation' in name else '', pass_ms=round(acc['pass_ms'], 1), run=run))
rows = [r for r in rows if not (r['fig'] == 'account' and r['slots'] < 64)]      # below 1% loaded the bars are off the scale of the graph; the table keeps them
if T: notes['timeline'] = f"{sum(len(v) for v in T.values())} timeline requests at {len({k[0] for k in T})} loaded sizes"

# ridge head timelines: a fourth configuration in the same figures; change against the no head of its own run
TR, PR = read_timeline(G / 'ridge', 'ridge_slots')
for (s, mode), rs in sorted(TR.items()):
    if mode != 'new_ridge': continue
    ref = {r['prompt']: r for r in TR.get((s, 'demand'), [])}; x, xl = pct(s), plab(s); run = f'step34_loaded_space/ridge_slots{s} [new_ridge, timeline]'
    tsum[(s, mode)] = timeline_rows(rs, PR[(s, mode)], ref, '', RIDGE, RIDGE, x, xl, s, run)
    copy = st.mean(num(r['copy_ms']) for r in rs)
    for p, prs in sorted(PR[(s, mode)].items()):
        if p == 0 or len(prs) < max(5, len(rs) - 2) or p > 60: continue
        acc = {k: st.mean(float(r[k]) for r in prs) for k in ACC}
        for i, (name, f) in enumerate(KINDS):
            ms = f(acc)
            rows.append(dict(key=slug('pass', RIDGE, s, p, name), fig='pass', panel=f'{RIDGE} · {xl}', series=name, order=i, x=p, xlabel=str(p), slots=s, n=len(prs),
                             value=round(ms / copy * SLOT_BYTES / GIB, 4), gib_s=round(ms / copy * SLOT_BYTES / GIB / (acc['pass_ms'] / 1000), 3),
                             pct_compute=round(100 * ms / COMPUTE(acc), 2) if 'computation' in name else '', pass_ms=round(acc['pass_ms'], 1), run=run))
rows = [r for r in rows if not (r['fig'] == 'account' and r['slots'] < 64)]
for r in rows:      # predictor and dispatch time of both heads beside the head-to-head numbers (from the timeline requests)
    if r['fig'] != 'heads': continue
    for tag, mode in (('ridge', 'new_ridge'), ('mlp', 'new_mlp')):
        t = tsum.get((r['slots'], mode))
        if t: r['pred_ms_' + tag] = t['predictor_ms']; r['mgmt_s_' + tag] = t['mgmt_s']
rows = [r for r in rows if r['fig'] != 'heads'] + sorted((r for r in rows if r['fig'] == 'heads'), key=lambda r: r['slots'])      # the table is drawn in row order

# prefetch budget with timelines (timeline-only runs): x = budget per layer, one panel per head and loaded size; no head is budget 0
TB, PB = read_timeline(G / 'budget', 'budget_slots')
for (s, mode), rs in sorted(TB.items()):
    xl = plab(s); ref = {r['prompt']: r for r in TB.get((s, 'demand'), [])}; run = f'step34_loaded_space/budget_slots{s} [{mode}, timeline]'
    heads = {'new_mlp': 'MLP head', 'oracle': 'Oracle'}
    for head, hname in heads.items():
        if mode != 'demand' and not mode.startswith(head + ':'): continue
        budget = 0 if mode == 'demand' else int(mode.split(':')[1])
        timeline_rows(rs, PB[(s, mode)], ref, 'b', f'{hname} · {xl}', f'{hname}, {xl} loaded', budget, str(budget), s, run, dict(budget=budget))

# cheaper dispatch (--plan-fast: same prefetch decisions, less host work), timeline-only runs, against the original at the same size
TF, PF = read_timeline(G / 'planfast', 'planfast_slots')
for (s, mode), rs in sorted(TF.items()):
    if mode not in LABEL or mode == 'demand' or (s, mode) not in tsum: continue
    ref = {r['prompt']: r for r in TF.get((s, 'demand'), [])}; o = tsum[(s, mode)]
    f = timeline_rows(rs, PF[(s, mode)], ref, 'pf', LABEL[mode], LABEL[mode], pct(s), plab(s), s, f'step34_loaded_space/planfast_slots{s} [{mode}, timeline]')
    rows.append(dict(key=slug('pfcmp', LABEL[mode], s), fig='pfcmp', panel=LABEL[mode], series=f'{plab(s)} · {LABEL[mode]}', x=pct(s), xlabel=plab(s), slots=s, n=len(rs),
                     ratio_orig=o['ratio'], ratio_fast=f['ratio'], mgmt_orig=o['mgmt_s'], mgmt_fast=f['mgmt_s'], lat_orig=o['latency_s'], lat_fast=f['latency_s'],
                     hidden_comp_orig=o['hidden_comp_s'], hidden_comp_fast=f['hidden_comp_s'], prefetches=f['prefetches'], run=f['run']))

# midterm benchmark against its reruns (step33_midterm_repro/compare.py)
cmp_file = root / 'step33_midterm_repro/comparison.json'
if cmp_file.exists():
    cmp = json.load(open(cmp_file)); names = dict(demand='No head', old_ridge='Ridge head, earlier version', new_ridge='Ridge head', new_mlp='MLP head', oracle='Oracle', belady='Oracle with Belady eviction')
    for slots in (64, 8):
        for i, (mode, name) in enumerate(names.items()):
            ref, team, proto = (cmp.get(f'{slots}|{mode}|{k}') for k in ('midterm', 'team_code', 'prototype_flags_off'))
            if not ref or not team: continue
            rows.append(dict(key=slug('repro', slots, mode), fig='repro', series=f'{plab(slots)} · {name}', x=slots * 10 + i, xlabel=plab(slots), slots=slots, run='step33_midterm_repro',
                             mid_s=round(ref['mean_s'], 2), team_s=round(team['mean_s'], 2), mid_ratio=round(ref['ratio'], 4), team_ratio=round(team['ratio'], 4),
                             proto_s=round(proto['mean_s'], 2) if proto else '', proto_ratio=round(proto['ratio'], 4) if proto else '', copies=round(team['loads']),
                             used_pct=round(team['used_pct'], 1) if team['prefetch'] else ''))

keys = []
for r in rows:
    for k in r:
        if k not in keys: keys.append(k)
# the first row names every column; the others carry only the columns they use (the page reads a missing field as empty)
rows = [{k: rows[0].get(k, '') for k in keys}] + [{k: v for k, v in r.items() if v != '' and not (r['fig'] == 'pass' and k == 'run')} for r in rows[1:]]
used = {(sizes[s][0], sizes[s][1]) for s in sizes}
meta = [dict(label='build.py', value=open(__file__).read(), type='code', lang='python'),
        dict(label='Loaded sizes', value=', '.join(f'{plab(s)} = {s:,} slots ({sizes[s][0]}/{sizes[s][1]})' for s in sorted(sizes))),
        dict(label='Dropped as host stalls', value=str({f'{k[0]}/{k[1]}': v for k, v in dropped.items() if k in used or k[0] == 'step32_original_tradeoff'} or 'none')),
        dict(label='Timeline', value=notes.get('timeline', 'not built yet'))]
json.dump(dict(rows=rows, meta=meta), open(G / 'figures.json', 'w'), separators=(',', ':'))
print(len(rows), 'rows;', meta[2]['value'], ';', meta[3]['value'])
for s in sorted(table):
    t = table[s]; o = t.get('oracle')
    print(plab(s).rjust(7), str(s).rjust(5), t['demand']['latency_s'], t['new_mlp']['latency_s'], t['new_mlp']['ratio'], t['new_mlp']['faster'], o['latency_s'] if o else '-', o['ratio'] if o else '-',
          '| copies', t['demand']['copies'], t['new_mlp']['copies'], 'pre', t['new_mlp']['prefetched'], 'bad%', t['new_mlp']['bad_pct'], '| hit', t['demand']['hit_rate'], t['new_mlp']['hit_rate'], sizes[s][0])
