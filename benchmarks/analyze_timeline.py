"""Where every expert copy sits in time: hidden behind computation or exposed as a stall, by type (CPU only).
usage: analyze_timeline.py OUT_DIR RUN_DIR [RUN_DIR ...]

Works on any run made with `capacity_experiment.py --timeline N` (step34 runner): RUN_DIR/timeline/*.npz holds, for each
diagnostic request, every expert load (key, prefetch or demand, host submission time, GPU completion time, host time of
its first use and of its eviction), every layer (host times around prepare/finish, GPU completion of its kernel) and
every demand group (host times of ensure_experts and the last-submitted load among the experts it needs).

Definitions
  copy interval   The transfer stream is FIFO, so load i occupies the link from max(done[i-1], submit[i]) to done[i],
                  capped at 1.25 x the run's median back-to-back copy time (a longer gap is the stream waiting, not copying).
  type            demand        loaded because a layer found it missing
                  good prefetch loaded ahead and used before it was evicted (ready = landed before the first use,
                                late = still in flight at the first use)
                  bad prefetch  loaded ahead and never used before eviction or the end of the request
  stall           For each demand group: from the host entering ensure_experts until the last load the group needs has
                  completed on the GPU. The layer cannot run in that interval. Everything else is unstalled time
                  (the model computes, drafts, samples; the host plans): the time in which a copy costs no latency.
  exposed / hidden  The part of a copy interval inside / outside a stall interval.
  hidmgmt         The part of the hidden time that overlaps host management on the critical path (see below): the copy
                  runs while the host plans or dispatches, not while the model computes. hidden - hidmgmt is the copy
                  time hidden behind everything else (model layers, draft, sampling, engine).
  between layers  Host time from the end of finish_layer of one MoE layer to prepare_layer of the next in the same pass
                  (the rest of the block and the next block's attention and router), and the part of it with a copy running.
  pass            Pass p runs from the end of layer 47 of pass p-1 to the end of layer 47 of pass p (pass 0, the prefill,
                  from the start marker). A copy is counted in the pass in which it completes.
Each pass's time therefore splits exactly into eight parts: {stalled, unstalled} x {demand copy, good-prefetch copy,
bad-prefetch copy, link idle}. Request totals add host management and predictor time from the same log / counters:
  management  prepare_layer (prefetch planning before the layer's loads) + ensure_experts after its stall ended
              + finish_layer after the layer's kernel had completed on the GPU + begin_pass ranking (scheduler counter)
  predictor   feature copy + preprocessing + projection + capture enqueue (prediction counters)
  base        request latency - stall - management - predictor
GPU times are rescaled by host_span / gpu_span (both clocks read at the start and end markers).

Outputs in OUT_DIR: timeline_requests.csv (one row per request), timeline_passes.csv (one row per request and pass),
timeline_summary.json (means per run and mode over the kept requests). A request is dropped from the summary if its
unstalled time per pass is 40 ms above the lower quartile of its run and mode family (host stall, see step19).
Not applied below 24 slots, where a layer runs in several rounds and compute time per pass differs by prompt.
"""
import csv, json, sys, statistics as st
from collections import defaultdict
from pathlib import Path
import numpy as np

SLOT_BYTES = 9437184; GIB = 2 ** 30
TYPES = ('demand', 'good', 'bad')


def analyze(npz, row):
    d = np.load(npz)
    scale = float(d['host_span_ms']) / float(d['gpu_span_ms'])
    assert abs(scale - 1) < 2e-3, (npz, scale)
    done = d['load_done_ms'] * scale; n = len(done)
    sub = d['load_submit_ms']; use = d['load_first_use_ms']; pre = d['load_prefetch'].astype(bool)
    assert n and np.all(np.diff(done) >= -1e-6), 'transfer stream is not FIFO?'
    prev = np.concatenate([[0.0], done[:-1]])
    raw = done - np.maximum(prev, sub)
    queued = sub < prev - 0.05
    copy = float(np.median(raw[queued])) if queued.sum() > 50 else 0.7045
    busy = np.clip(raw, 0.0, 1.25 * copy); begin = done - busy
    used = ~np.isnan(use)
    typ = np.where(~pre, 0, np.where(used, 1, 2))
    assert used[~pre].all(), 'a demand load without a use'
    late = pre & used & (done > use + 0.05)

    # stall intervals, one per demand group
    gs = d['group_start_ms']; need = d['group_need']
    ge = np.where(need >= 0, done[np.clip(need, 0, None)], -np.inf)
    se = np.maximum(gs, ge)
    order_slip = np.maximum(se[:-1] - gs[1:], 0.0)                 # a stall end after the next group's start (should be ~0)
    se[:-1] = np.minimum(se[:-1], gs[1:])
    length = se - gs; cum = np.concatenate([[0.0], np.cumsum(length)])

    def stalled_until(t):
        k = np.searchsorted(gs, t, side='right') - 1
        inside = np.clip(t - gs[np.clip(k, 0, None)], 0.0, length[np.clip(k, 0, None)])
        return np.where(k >= 0, cum[np.clip(k, 0, None)] + inside, 0.0)

    exposed = stalled_until(done) - stalled_until(begin); hidden = busy - exposed
    assert exposed.min() > -1e-6 and hidden.min() > -1e-6

    # host management intervals on the critical path (all outside stalls): prepare_layer, ensure_experts after its stall
    # ended, finish_layer after the layer's kernel had completed. A copy running in one of them is hidden behind the
    # host's own cache work, not behind model computation.
    kernel = d['layer_kernel_done_ms'] * scale
    ms = np.concatenate([d['layer_prepare_ms'], np.maximum(gs, se), np.maximum(d['layer_finish_ms'], kernel)])
    me = np.concatenate([d['layer_prepared_ms'], d['group_end_ms'], d['layer_finished_ms']])
    o = np.argsort(ms, kind='stable'); ms, me = ms[o], np.maximum(me[o], ms[o])
    me[:-1] = np.minimum(me[:-1], ms[1:])
    mlen = me - ms; mcum = np.concatenate([[0.0], np.cumsum(mlen)])

    def managed_until(t):
        k = np.searchsorted(ms, t, side='right') - 1
        inside = np.clip(t - ms[np.clip(k, 0, None)], 0.0, mlen[np.clip(k, 0, None)])
        return np.where(k >= 0, mcum[np.clip(k, 0, None)] + inside, 0.0)

    behind_mgmt = np.minimum(managed_until(done) - managed_until(begin), hidden)

    # computation between the end of one layer's finish_layer (where prefetches are dispatched) and the next layer's
    # prepare_layer in the same pass, and how much of it the link was copying
    bcum = np.concatenate([[0.0], np.cumsum(busy)])

    def busy_until(t):
        k = np.searchsorted(done, t, side='left'); kk = np.clip(k, 0, n - 1)
        return bcum[np.clip(k, 0, n)] + np.where(k < n, np.clip(t - begin[kk], 0.0, busy[kk]), 0.0)

    same = d['layer_pass'][1:] == d['layer_pass'][:-1]
    g0, g1 = d['layer_finished_ms'][:-1][same], d['layer_prepare_ms'][1:][same]
    between = float(np.maximum(g1 - g0, 0.0).sum()); between_busy = float((busy_until(g1) - busy_until(g0)).sum())

    # passes
    lp, lid = d['layer_pass'], d['layer_id']
    ends = d['layer_finished_ms'][lid == lid.max()]
    edges = np.concatenate([[0.0], ends]); passes = len(ends)
    which = np.clip(np.searchsorted(ends, done, side='left'), 0, passes - 1)
    stall_at = stalled_until(edges); mgmt_at = managed_until(edges)
    per_pass = []
    for p in range(passes):
        m = which == p; dur = edges[p + 1] - edges[p]; stall = stall_at[p + 1] - stall_at[p]
        r = dict(passno=p, pass_ms=dur, stall_ms=stall, unstalled_ms=dur - stall, mgmt_ms=float(mgmt_at[p + 1] - mgmt_at[p]), loads=int(m.sum()))
        for i, name in enumerate(TYPES):
            mm = m & (typ == i)
            r[f'n_{name}'] = int(mm.sum()); r[f'exposed_{name}_ms'] = float(exposed[mm].sum()); r[f'hidden_{name}_ms'] = float(hidden[mm].sum()); r[f'hidmgmt_{name}_ms'] = float(behind_mgmt[mm].sum())
        r['n_good_late'] = int((m & late).sum())
        r['stall_idle_ms'] = stall - sum(r[f'exposed_{k}_ms'] for k in TYPES)
        r['unstalled_idle_ms'] = dur - stall - sum(r[f'hidden_{k}_ms'] for k in TYPES)
        per_pass.append(r)

    # management on the critical path
    prep = float(np.nansum(d['layer_prepared_ms'] - d['layer_prepare_ms']))
    after = float(np.maximum(d['group_end_ms'] - np.maximum(gs, se), 0.0).sum())
    fin = float(np.maximum(d['layer_finished_ms'] - np.maximum(d['layer_finish_ms'], kernel), 0.0).sum())
    fin_all = float((d['layer_finished_ms'] - d['layer_finish_ms']).sum())
    m = row['diagnostics']['measurement']; ex = m['execution']; sch = defaultdict(int, ex['scheduler']); lc = defaultdict(int, ex['load_lifecycle']['counts'])
    ps = defaultdict(int, (m.get('prediction') or {}).get('stats') or {})
    predictor = (ps['feature_copy_ns'] + ps['preprocessing_ns'] + ps['projection_ns'] + ps['capture_enqueue_ns']) / 1e6
    ranking = sch['prediction_ranking_ns'] / 1e6
    latency = row['timing']['request_latency_ms']
    stall = float(length.sum()); management = prep + after + fin + ranking
    assert n == ex['cache_loads'] and int(pre.sum()) == sch['speculative_loads'] and int((typ == 1).sum()) == lc['speculative_unique_used'], (npz, n, ex['cache_loads'])
    lead = (use - done)[pre & used]
    tot = lambda key: float(sum(r[key] for r in per_pass))
    req = dict(latency_ms=latency, ttft_ms=row['timing']['ttft_ms'], passes=passes, copy_ms=copy, clock_scale=scale, timeline_span_ms=float(ends[-1]),
               loads=n, n_demand=int((typ == 0).sum()), n_good=int((typ == 1).sum()), n_bad=int((typ == 2).sum()), n_good_late=int(late.sum()),
               uses=lc['demand_uses'], hits=ex['cache_hits'], reloads_after_prefetch_eviction=lc['reloads_after_speculative_admission'],
               bad_evicted=lc['speculative_evicted_never_used'], bad_resident_at_end=lc['speculative_resident_never_used'],
               stall_ms=stall, management_ms=management, predictor_ms=predictor, base_ms=latency - stall - management - predictor,
               mgmt_prepare_ms=prep, mgmt_after_stall_ms=after, mgmt_finish_ms=fin, mgmt_finish_overlapped_ms=fin_all - fin, mgmt_ranking_ms=ranking,
               stall_idle_ms=tot('stall_idle_ms'), unstalled_ms=tot('unstalled_ms'), unstalled_idle_ms=tot('unstalled_idle_ms'),
               lead_median_ms=float(np.median(lead)) if len(lead) else '', lead_p10_ms=float(np.percentile(lead, 10)) if len(lead) else '',
               order_slip_ms=float(order_slip.sum()), stalled_groups=int((length > 0.05).sum()), groups=len(gs),
               mgmt_intervals_ms=float(mlen.sum()), layer_steps=int(same.sum()), between_layers_ms=between, between_layers_busy_ms=between_busy,
               **{f'{side}_{k}_ms': tot(f'{side}_{k}_ms') for side in ('exposed', 'hidden', 'hidmgmt') for k in TYPES})
    return req, per_pass


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    requests, passes = [], []
    for run in map(Path, sys.argv[2:]):
        cfg = json.load(open(run / 'config.json'))
        rows = [json.loads(l) for l in open(run / 'requests.jsonl')]
        measured = {(r['mode'], r['prompt_id'], r['max_tokens']): r['timing']['request_latency_ms'] for r in rows if r['kind'] == 'measured'}
        for r in rows:
            if r['kind'] != 'timeline': continue
            req, per_pass = analyze(run / 'timeline' / r['timeline']['file'], r)
            key = dict(step=run.parent.name, run=run.name, slots=cfg['slots'], loaded_pct=round(100 * cfg['slots'] / 6144, 2), mode=r['mode'], prompt=r['prompt_id'], tokens=r['max_tokens'])
            ref = measured.get((r['mode'], r['prompt_id'], r['max_tokens']))
            requests.append(dict(key, measured_latency_ms=ref if ref else '', **req))
            passes += [dict(key, **p) for p in per_pass]
    # host-stall filter per run and mode
    groups = defaultdict(list)
    for r in requests: groups[(r['step'], r['run'], r['mode'])].append(r)
    for rs in groups.values():
        per = sorted(r['unstalled_ms'] / r['passes'] for r in rs); base = per[len(per) // 4]
        # below 24 slots a layer (3 positions x 8 experts) may not fit and runs in several rounds, so compute time per pass
        # differs by prompt for a real reason: no filter there
        for r in rs: r['kept'] = int(r['slots'] < 24 or r['unstalled_ms'] / r['passes'] <= base + 40)
    kept = {(r['step'], r['run'], r['mode'], r['prompt']): r['kept'] for r in requests}
    for p in passes: p['kept'] = kept[(p['step'], p['run'], p['mode'], p['prompt'])]
    for name, rows in (('timeline_requests.csv', requests), ('timeline_passes.csv', passes)):
        with open(out / name, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
            for r in rows: w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    summary = {}
    print(f"{'run':22s} {'mode':9s} {'n':>2s} {'lat s':>6s} {'ovh%':>5s} {'copies':>7s} {'demand':>7s} {'good':>6s} {'bad':>6s} {'late':>5s} | per request, s: {'stall':>6s} {'=dem':>6s} {'+good':>6s} {'+bad':>6s} {'+idle':>6s} | {'unstalled':>9s} {'hid good':>8s} {'hid bad':>7s} {'idle':>6s} | {'mgmt':>5s} {'pred':>5s} {'base':>6s} | hidden share of copy time: {'dem':>4s} {'good':>5s} {'bad':>5s}")
    for (step, run, mode), rs in groups.items():
        ks = [r for r in rs if r['kept']]
        m = lambda k: st.mean(r[k] for r in ks)
        share = lambda k: 100 * m(f'hidden_{k}_ms') / max(m(f'hidden_{k}_ms') + m(f'exposed_{k}_ms'), 1e-9)
        over = [100 * (r['latency_ms'] / r['measured_latency_ms'] - 1) for r in ks if r['measured_latency_ms']]
        numeric = [k for k, v in ks[0].items() if isinstance(v, (int, float)) and k not in ('slots', 'tokens', 'kept')]
        s = {k: m(k) for k in numeric}
        s.update(n=len(ks), dropped=len(rs) - len(ks), slots=ks[0]['slots'], loaded_pct=ks[0]['loaded_pct'], overhead_pct=st.mean(over) if over else None,
                 **{f'hidden_share_{k}_pct': share(k) for k in TYPES})
        summary[f'{step}/{run}|{mode}'] = s
        print(f"{run:22s} {mode:9s} {len(ks):2d} {m('latency_ms')/1000:6.2f} {(st.mean(over) if over else float('nan')):5.2f} {m('loads'):7.0f} {m('n_demand'):7.0f} {m('n_good'):6.0f} {m('n_bad'):6.0f} {m('n_good_late'):5.0f} | {'':15s} "
              f"{m('stall_ms')/1000:6.2f} {m('exposed_demand_ms')/1000:6.2f} {m('exposed_good_ms')/1000:6.2f} {m('exposed_bad_ms')/1000:6.2f} {m('stall_idle_ms')/1000:6.2f} | {m('unstalled_ms')/1000:9.2f} {m('hidden_good_ms')/1000:8.2f} {m('hidden_bad_ms')/1000:7.2f} {m('unstalled_idle_ms')/1000:6.2f} | "
              f"{m('management_ms')/1000:5.2f} {m('predictor_ms')/1000:5.2f} {m('base_ms')/1000:6.2f} | {'':26s} {share('demand'):4.1f} {share('good'):5.1f} {share('bad'):5.1f}")
    json.dump(summary, open(out / 'timeline_summary.json', 'w'), indent=1)
    print(len(requests), 'timeline requests,', sum(1 - r['kept'] for r in requests), 'dropped as host stalls ->', out)


if __name__ == '__main__':
    main()
