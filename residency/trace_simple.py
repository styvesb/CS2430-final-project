"""Offline interpretations for Simple View; source records remain unchanged."""
import json
from .trace_viewer import signature


def read(store, where='', args=()):
    if store.meta['signature'] != signature(store.trace):
        raise ValueError('Trace changed; refusing stale offsets')
    with store.connect() as db, store.trace.open('rb') as stream:
        for row in db.execute('select offset,length from events '+where,args):
            stream.seek(row['offset']);yield json.loads(stream.read(row['length']))


def ref(e):
    if e is None:return None
    return {k:e.get(k) for k in ('sequence','event_id','event_type','host_monotonic_ns','wall_time_utc',
        'time_domain','measurement_kind','verification_pass_id','origin_pass_id','consumer_pass_id','proposal_id')}


def scope(request):
    return ('request_id is null',[]) if request=='(unrecorded)' else ('request_id=?',[request])


def catalog(store):
    with store.connect() as db:
        requests=[r[0] or '(unrecorded)' for r in db.execute('select distinct request_id from events order by request_id')]
        layers=[r[0] for r in db.execute('select distinct layer_id from events where layer_id is not null order by layer_id')]
    return dict(requests=requests,layers=layers,gaps=store.meta['gaps'],shared_clock=store.meta['shared_clock'])


def passes(store, request):
    clause,args=scope(request)
    return [dict(ref(e),positions=e['payload'].get('positions'),tokens=e['payload'].get('tokens'))
        for e in read(store,'where '+clause+' and event_type="target.inputs" order by sequence',args)]


def changed_slots(before, after):
    """Observed ownership/state deltas, not a reconstruction between observations."""
    old={s['slot_id']:s for s in before}
    keys=('state','layer_id','expert_id','generation','transfer_id','settled','predecessor')
    return [s for s in after if any(s.get(k)!=old.get(s['slot_id'],{}).get(k) for k in keys)]


def transfers(events, selected_pass):
    groups={}
    for e in events:
        if e['event_type']=='cuda.duration':continue  # duration operation IDs are not load IDs
        tid=e.get('transfer_id')
        if tid:groups.setdefault((e['producer_id'],tid),[]).append(e)
    result=[]
    for (producer,tid),group in groups.items():
        if not any(e.get('verification_pass_id')==selected_pass for e in group):continue
        enqueue=next((e for e in group if e['event_type'] in ('transfer.enqueue','transfer.sync.reserved')),None)
        completed=next((e for e in group if e['event_type']=='transfer.sync.ready' or
            (e['event_type']=='cache.transition' and e['payload'].get('transition')=='completion_observed' and not e['payload'].get('failed'))),None)
        ready=next((e for e in group if e['event_type']=='transfer.sync.ready' or
            (e['event_type']=='cache.transition' and e['payload'].get('transition')=='ready')),None)
        needs=[e for e in group if e.get('verification_pass_id')==selected_pass and e['event_type']=='cache.transition' and e['payload'].get('transition')=='acquire']
        acquire=needs[0] if needs else None
        demands=[e for e in events if acquire and e['event_type']=='cache.demand'
            and e['producer_id']==producer and e.get('expert_id')==acquire.get('expert_id')
            and e.get('verification_pass_id')==selected_pass and e['sequence']<=acquire['sequence']]
        need=demands[-1] if demands else acquire
        dependencies=[e for e in group if e.get('verification_pass_id')==selected_pass and
            (e['event_type']=='transfer.wait_dependency' or (e['event_type']=='cache.transition' and e['payload'].get('safe_via_dependency')))]
        comparable=need and ready and need.get('host_monotonic_ns') is not None and ready.get('host_monotonic_ns') is not None and need.get('time_domain')==ready.get('time_domain') and not (need.get('time_domain') or 'unaligned').startswith('unaligned')
        safe_before='READY at recorded demand' if need and need['payload'].get('state')=='READY' else 'observed READY before need' if comparable and ready['host_monotonic_ns']<=need['host_monotonic_ns'] else 'not observed READY before need' if need else 'no captured need in selected pass'
        result.append(dict(producer=producer,transfer=tid,expert=group[0].get('expert_id'),slot=group[0].get('cache_slot_id'),
            reason=enqueue['payload'].get('reason','unknown') if enqueue else 'submission missing',
            start=ref(enqueue),completion_observed=ref(completed),ready=ref(ready),need=ref(need),
            readiness=safe_before,dependency=ref(dependencies[0]) if dependencies else None,
            wait='compute dependency recorded; physical stall unknown' if dependencies else 'no dependency observed; absence does not prove no wait',
            first_sequence=min(e['sequence'] for e in group)))
    return sorted(result,key=lambda r:r['first_sequence'])


def simple(store, request, pass_id, layer):
    clause,args=scope(request)
    target_events=list(read(store,'where '+clause+' and verification_pass_id=? and event_type in ("target.inputs","target.received","target.forward.start","target.forward.end","tokens.decision","tokens.emitted","prediction.consume") order by sequence',args+[pass_id]))
    target=next((e for e in target_events if e['event_type']=='target.inputs'),None)
    if target is None:raise ValueError('No recorded target input for this request/pass')
    proposal=target.get('proposal_id');origin=None;correlation='no published proposal identity';pubs=[]
    if target['payload'].get('phase')=='prefill':
        correlation='Prefill has no incoming draft. Drafts generated during this cycle are shown with their later consumer.'
    if proposal:
        pubs=list(read(store,'where '+clause+' and proposal_id=? and event_type="proposal.publish" order by sequence',args+[proposal]))
        if pubs:origin=pubs[0].get('origin_pass_id');correlation='explicit published identity and target input'
    identity_matches=True
    if pubs:
        identity=pubs[0]['payload'].get('identity',{})
        identity_matches=(identity.get('tokens')==target['payload'].get('tokens',[])[1:] and
            ('positions' not in identity or identity['positions']==target['payload'].get('positions',[])[1:]))
        if not identity_matches:correlation='Recorded proposal ID contradicts target tokens/positions; ranking comparison withheld'
    inferred=[]
    if origin is None and target['payload'].get('phase')!='prefill':
        candidates=list(read(store,'where '+clause+' and event_type="draft.proposed" and sequence<? order by sequence desc',args+[target['sequence']]))
        for e in candidates:
            if (e['payload'].get('token_ids')==target['payload'].get('tokens',[])[1:] and
                e['payload'].get('target_start')==(target['payload'].get('positions') or [None])[0] and e['producer_id']==target['producer_id']):
                origin=e.get('origin_pass_id');inferred=[e];correlation='inferred from earlier draft token/target-start match; no identity';break
    relevant_types=('draft.invocation.start','draft.generation.start','draft.generation.end','draft.proposed',
        'ridge.feature.enqueued','ridge.input.available','ridge.project.start','ridge.project.end','prediction.publish','proposal.publish')
    origins=[]
    if origin:
        origins=list(read(store,'where '+clause+' and origin_pass_id=? and event_type in ('+','.join('?' for _ in relevant_types)+') order by sequence',args+[origin]+list(relevant_types)))
    pred=next((e for e in origins if e['event_type']=='prediction.publish' and e.get('proposal_id')==proposal),None) if proposal else None
    if not identity_matches:pred=None
    ranks=pred['payload'].get('rankings',[]) if pred else []
    ranking=ranks[layer] if layer>=0 and layer<len(ranks) else None
    layer_types=('moe.layer.start','moe.layer.end','router.select.start','router.select.end','router.rows','cache.demand','cache.snapshot','cache.transition','transfer.enqueue','transfer.sync.reserved','transfer.sync.ready','transfer.wait_dependency','expert.execute.start','expert.execute.end','cuda.duration')
    layer_events=list(read(store,'where '+clause+' and layer_id=? and event_type in ('+','.join('?' for _ in layer_types)+') order by sequence',args+[layer]+list(layer_types)))
    current=[e for e in layer_events if e.get('verification_pass_id')==pass_id]
    routes=[];predicted={r['expert_id'] for r in ranking} if ranking is not None else None
    for e in current:
        if e['event_type']=='router.rows':
            for r in e['payload'].get('rows',[]):
                routes.append(dict(r,event=ref(e),matches=[x for x in r['experts'] if x in predicted] if predicted is not None else None))
    important=[e for e in current if e['event_type'] in ('moe.layer.start','moe.layer.end','router.select.start','router.select.end','expert.execute.start','expert.execute.end')]
    timeline={e['event_id']:e for e in origins+target_events+important+inferred}
    compatible=len({e.get('time_domain') for e in timeline.values()})==1 and not (target.get('time_domain') or 'unaligned').startswith('unaligned') and all(e.get('host_monotonic_ns') is not None for e in timeline.values())
    ordered=sorted(timeline.values(),key=lambda e:(e['host_monotonic_ns'],e['sequence']) if compatible else e['sequence'])
    from .trace_report import decision_payload
    decisions=[dict(event=ref(e),interpretation=decision_payload(e,{pass_id:target}) if target.get('host_monotonic_ns') is not None and e.get('host_monotonic_ns') is not None else e['payload'],raw=e['payload']) for e in target_events if e['event_type']=='tokens.decision']
    initial=next(read(store,'where '+clause+' and producer_id=? and event_type in ("cache.snapshot","cache.transition") order by sequence limit 1',args+[target['producer_id']]),None)
    entry=next((e for e in current if e['event_type']=='cache.snapshot' and e['payload'].get('transition')=='moe.entry'),None)
    end=next((e for e in current if e['event_type']=='moe.layer.end'),None)
    last=next((e for e in reversed(current) if 'slots' in e['payload'] and (end is None or e['sequence']<=end['sequence'])),None)
    snapshots=dict(initial=ref(initial),entry=ref(entry),last_before_exit=ref(last),exit=ref(end))
    missing=[]
    if not identity_matches:missing.append('Proposal/input mismatch: cannot confirm causality')
    if any(e.get('host_monotonic_ns') is None for e in timeline.values()):missing.append('Some host timestamps unavailable; no shared ordering interval asserted')
    for label,observed in [('EAGLE origin',origin),('Ridge publication',pred),('layer entry snapshot',entry),('layer finish',end)]:
        if not observed:missing.append(label+' unavailable in capture (may be inapplicable to this pass/mode)')
    return dict(request=request,pass_id=pass_id,layer=layer,proposal=proposal,origin=origin,correlation=correlation,
        compatible_clock=compatible,anchor_ns=store.meta['first_ns'] if store.meta['shared_clock'] else None,
        timeline=[dict(ref(e),payload={k:v for k,v in e['payload'].items() if k!='rankings'}) for e in ordered],
        ranking=ranking,prediction=ref(pred),ranking_consumed=any(e['event_type']=='prediction.consume' and e.get('proposal_id')==proposal for e in target_events),routes=routes,decisions=decisions,
        emitted=[dict(event=ref(e),payload=e['payload']) for e in target_events if e['event_type']=='tokens.emitted'],
        transfers=transfers(layer_events,pass_id),snapshots=snapshots,missing=missing,
        cuda=[dict(event=ref(e),payload=e['payload']) for e in current if e['event_type']=='cuda.duration' and e['payload'].get('label') in ('moe.layer','expert.execute','demand.acquire')])


def residency(store, params):
    clause,args=scope(params['request']);cursor=int(params.get('cursor',0));layer=params.get('layer')
    if params.get('pass'):clause+=' and verification_pass_id=?';args.append(params['pass'])
    if layer is not None and layer!='':clause+=' and layer_id=?';args.append(int(layer))
    events=list(read(store,'where '+clause+' and sequence>? and event_type in ("cache.snapshot","cache.transition") and not (summary like "acquire%" or summary like "release%" or summary like "reader_completed%") order by sequence limit 51',args+[cursor]))
    result=[]
    for e in events[:50]:
        previous=next(read(store,'where producer_id=? and sequence<? and event_type in ("cache.snapshot","cache.transition") order by sequence desc limit 1',[e['producer_id'],e['sequence']]),None)
        slots=e['payload'].get('slots',[])
        result.append(dict(event=ref(e),transition=e['payload'].get('transition'),expert=e.get('expert_id'),layer=e.get('layer_id'),slot=e.get('cache_slot_id'),
            previous=ref(previous),delta=changed_slots(previous['payload'].get('slots',[]) if previous else [],slots),
            counts={state:sum(s['state']==state for s in slots) for state in sorted({s['state'] for s in slots})},capacity=len(slots)))
    return dict(observations=result,more=len(events)>50)


def dispatch(store, path, params):
    if path=='/api/simple/catalog':return catalog(store)
    if path=='/api/simple/passes':return passes(store,params['request'])
    if path=='/api/simple/view':return simple(store,params['request'],params['pass'],int(params['layer']))
    if path=='/api/simple/residency':return residency(store,params)
    raise ValueError('Unknown Simple View endpoint')
