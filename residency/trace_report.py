"""Offline merger, conservative validator, and researcher-facing Markdown report."""
from collections import Counter, defaultdict
from bisect import bisect_right
import heapq
import json
from pathlib import Path


def merge(records):
    """Producer order is authoritative. Cross-domain order is presentation only."""
    producers = defaultdict(list)
    for event in records:
        producers[event['producer_id']].append(event)
    for events in producers.values():
        events.sort(key=lambda e:e['producer_sequence'])
    domains = {e['time_domain'] for e in records}
    aligned = len(domains)==1 and not next(iter(domains), 'unaligned').startswith('unaligned')
    # Preserve producer order AND explicit cross-producer causal edges.
    indexed={e['event_id']:e for e in records}
    edges=defaultdict(set); degree={key:0 for key in indexed}
    def before(a,b):
        if a and b and a!=b and b not in edges[a]:
            edges[a].add(b); degree[b]+=1
    for group in producers.values():
        for a,b in zip(group,group[1:]): before(a['event_id'],b['event_id'])
    starts={e['operation_id']:e['event_id'] for e in records if e.get('operation_id') and e['event_type'].endswith('.start')}
    proposals={e['proposal_id']:e['event_id'] for e in records if e.get('proposal_id') and e['event_type']=='proposal.publish'}
    predictions={e['proposal_id']:e['event_id'] for e in records if e.get('proposal_id') and e['event_type']=='prediction.publish'}
    scheduled={e['verification_pass_id']:e['event_id'] for e in records if e['event_type']=='request.scheduled'}
    for e in records:
        before(starts.get(e.get('parent_operation_id')),e['event_id'])
        if e['event_type'] in ('target.inputs','proposal.matched','prediction.publish','prediction.consume'):
            before(proposals.get(e.get('proposal_id')),e['event_id'])
        if e['event_type']=='prediction.consume': before(predictions.get(e.get('proposal_id')),e['event_id'])
        if e['event_type']=='target.inputs': before(scheduled.get(e.get('verification_pass_id')),e['event_id'])
    heap=[]
    def enqueue(key):
        e=indexed[key]
        heapq.heappush(heap,((e['host_monotonic_ns'] if aligned else 0,e['producer_id'],e['producer_sequence']),key))
    for key,d in degree.items():
        if not d: enqueue(key)
    result=[]
    while heap:
        _,key=heapq.heappop(heap)
        result.append(dict(indexed[key], sequence=len(result)+1))
        for child in edges[key]:
            degree[child]-=1
            if not degree[child]: enqueue(child)
    if len(result)!=len(records):
        raise ValueError('Trace has duplicate IDs or cyclic causal/producer ordering; preserve shards for inspection')
    arrivals=[e for e in result if e['event_type']=='request.submitted']
    arrival=arrivals[0] if arrivals else None
    for e in result:
        e['relative_ms']=(e['host_monotonic_ns']-arrival['host_monotonic_ns'])/1e6 if arrival and e['time_domain']==arrival['time_domain'] and aligned else None
        e['clock_alignment']='verified_shared_monotonic_domain' if aligned else 'uncertain; cross-process durations unavailable'
    return result


def decision_payload(event, inputs):
    """Interpret scheduler placeholders using an earlier, same-pass input observation.

    Never changes the recorded payload. Missing or mismatched evidence leaves the
    original values intact so validation still detects contradictions.
    """
    p = event['payload']
    proposals = p.get('proposals', [])
    target = inputs.get(event.get('verification_pass_id'))
    if (not proposals or any(t != -1 for t in proposals) or target is None
            or target['producer_id'] != event['producer_id']
            or target.get('proposal_id') != event.get('proposal_id')
            or target['host_monotonic_ns'] >= event['host_monotonic_ns']):
        return p
    actual = target['payload'].get('tokens')
    positions = target['payload'].get('positions', [])
    if (target['payload'].get('phase') != 'verification' or actual is None
            or len(actual) != len(proposals)+1 or any(t < 0 for t in actual)
            or len(positions) != len(actual)
            or positions != list(range(positions[0], positions[0]+len(positions)))):
        return p
    accepted = p['accepted_length']
    resolved = actual[1:]
    return dict(p, proposals=resolved, accepted_prefix=resolved[:accepted],
                discarded_suffix=resolved[accepted+1:] if accepted < len(resolved) else [],
                interpretation='scheduler placeholders resolved from same-pass target.inputs',
                evidence_event_id=target['event_id'], recorded_proposals=proposals)


def validate(events):
    issues=[]
    for required_type in ('request.submitted', 'request.completed', 'run.metadata', 'run.worker_metadata'):
        if not any(e['event_type']==required_type for e in events):
            issues.append(dict(level='gap', message=f'Missing {required_type}; capture completeness unverified', event_id=None))
    def issue(level, message, e=None):
        issues.append(dict(level=level, message=message, event_id=e.get('event_id') if e else None))
    inputs={e['verification_pass_id']:e for e in events if e['event_type']=='target.inputs'}
    seen=set(); last={}; proposals={}; predictions=set(); transfers={}; slots={}; sampled={}
    incomplete=any(e['event_type']=='trace.limit' for e in events)
    required=('schema_version','event_id','producer_sequence','host_monotonic_ns','wall_time_utc','time_domain','source','request_id')
    for e in events:
        if any(e.get(k) is None for k in required): issue('violation','Missing required schema/timestamp field',e)
        if e['event_id'] in seen: issue('violation','Duplicate event ID',e)
        seen.add(e['event_id'])
        producer=e['producer_id']; previous=last.get(producer)
        if previous and (e['producer_sequence']<=previous[0] or e['host_monotonic_ns']<previous[1]): issue('violation','Producer order regressed',e)
        last[producer]=(e['producer_sequence'],e['host_monotonic_ns'])
        kind=e['event_type']; p=e['payload']; proposal=e.get('proposal_id'); pass_id=e.get('verification_pass_id')
        if kind=='proposal.publish': proposals[proposal]=p['identity']['tokens']
        if kind=='prediction.publish':
            predictions.add(proposal)
            ranks=p.get('rankings',[])
            if len(ranks)!=48 or any(len(r)!=8 or len({x['expert_id'] for x in r})!=8 for r in ranks): issue('violation','Prediction requires 48 distinct top-8 rows',e)
        if kind=='prediction.consume' and proposal not in predictions: issue('gap','Consumed prediction publication not observed (possibly another producer/domain)',e)
        if kind=='target.inputs' and proposal in proposals and p.get('tokens') and p['tokens'][1:]!=proposals[proposal]: issue('violation','Verification tokens differ from proposal',e)
        if kind=='tokens.decision':
            p=decision_payload(e, inputs)
            proposed=p['proposals']; accepted=p['accepted_length']; output=p['sampled_tokens']
            if accepted<0 or accepted>len(proposed) or p['accepted_prefix']!=proposed[:accepted] or output[:accepted]!=proposed[:accepted]: issue('violation','Invalid accepted prefix',e)
            if proposed and len(output)!=accepted+1: issue('violation','Speculative result lacks replacement/bonus',e)
            if p.get('first_rejected_position') != (accepted if accepted<len(proposed) else None): issue('violation','First rejection inconsistent',e)
            sampled[pass_id]=output
        if kind=='tokens.emitted' and pass_id in sampled and p['token_ids']!=sampled[pass_id][:len(p['token_ids'])]: issue('violation','Emitted tokens are not a sampled prefix',e)
        if kind=='cache.transition':
            tid=(producer,e.get('transfer_id')); transition=p['transition']
            if transition in ('reserve','reserve_ordered'): transfers[tid]={'submitted':False,'completed':False}
            if transition=='submit':
                if tid not in transfers: issue('gap','Submission has no captured reservation',e)
                else: transfers[tid]['submitted']=True
            if transition=='completion_observed':
                if tid not in transfers or not transfers[tid]['submitted']: issue('violation' if not incomplete else 'uncertainty','Completion before captured submission',e)
                else: transfers[tid]['completed']=True
            if transition=='ready' and tid in transfers and not transfers[tid]['completed']: issue('violation','READY before write completion',e)
        if kind in ('cache.transition','cache.snapshot'):
            owners=set()
            first_snapshot=not any(key[0]==producer for key in slots)
            for s in p.get('slots',[]):
                key=(producer,s['slot_id']); old=slots.get(key)
                if first_snapshot and s.get('transfer_id') and kind=='cache.snapshot':
                    transfers.setdefault((producer,s['transfer_id']), {'submitted':s.get('submitted',False),'completed':s.get('settled',False)})
                owner=(s.get('layer_id'),s.get('expert_id'))
                if s['state'] not in ('EMPTY','READY','LOADING','RETIRING'): issue('violation','Unknown slot state',e)
                if s['state']!='EMPTY':
                    if None in owner: issue('violation','Occupied slot lacks owner',e)
                    if owner in owners: issue('violation','Expert owns two slots',e)
                    owners.add(owner)
                if s['state']=='READY' and (s.get('settled') is False or s.get('predecessor')): issue('violation','READY has unsettled write or predecessor',e)
                predecessor=s.get('predecessor')
                if predecessor and (predecessor['state'] not in ('RETIRING','EMPTY') or predecessor['generation']>=s['generation']): issue('violation','Illegal overlapping slot generations',e)
                if old and s.get('generation') is not None and old.get('generation') is not None and s['generation']<old['generation']: issue('violation','Slot generation regressed',e)
                slots[key]=s
    if incomplete: issue('uncertainty','Capture hit a limit; lifecycle/linkage coverage is incomplete')
    if any(e.get('relative_ms') is None for e in events): issue('uncertainty','Request-relative timestamps unavailable for unaligned/missing arrival clock')
    final=[e for e in events if e['event_type']=='request.completed']
    emitted=[token for e in events if e['event_type']=='tokens.emitted' for token in e['payload']['token_ids']]
    if final and final[-1]['payload'].get('token_ids')!=emitted:
        issue('gap' if incomplete else 'violation','Final output differs from captured emitted token stream',final[-1])
    for tid,state in transfers.items():
        if state['submitted'] and not state['completed']: issue('uncertainty','Transfer completion not observed: '+str(tid))
    for kind in ('request.submitted','target.inputs','router.rows','tokens.emitted','request.completed'):
        if not any(e['event_type']==kind for e in events): issue('gap','Missing boundary: '+kind)
    issues.extend(validate_associations(events))
    return issues


def validate_associations(events):
    """Check identity consistency independently of presentation order/clock alignment."""
    issues=[]
    publications={e['proposal_id']:e for e in events if e['event_type']=='proposal.publish'}
    predictions={e['proposal_id']:e for e in events if e['event_type']=='prediction.publish'}
    inputs={e['verification_pass_id']:e for e in events if e['event_type']=='target.inputs'}
    consumed={}
    def issue(level,message,e):
        issues.append(dict(level=level,message=message,event_id=e['event_id']))
    for e in events:
        kind=e['event_type']; pid=e.get('proposal_id'); origin=e.get('origin_pass_id'); consumer=e.get('consumer_pass_id')
        pub=publications.get(pid)
        if kind.startswith(('ridge.','prediction.')) and pid:
            if pub is None:
                issue('gap','Prediction/Ridge event has no proposal publication',e)
            elif origin!=pub.get('origin_pass_id'):
                issue('violation','Prediction origin differs from proposal origin',e)
        if kind.startswith('ridge.') and not pid and not kind.startswith('ridge.feature.enqueued'):
            issue('gap','Ridge event lacks resolved proposal identity',e)
        if consumer is not None and kind!='prediction.consume':
            issue('violation','Consumer assigned before actual prediction consumption',e)
        if kind=='prediction.consume':
            if not consumer:
                issue('gap','Prediction consumption has unresolved consumer pass',e)
                continue
            if consumer!=e.get('verification_pass_id'):
                issue('violation','Consumer differs from observed verification pass',e)
            if pid in consumed:
                issue('violation','Prediction consumed more than once',e)
            consumed[pid]=consumer
            target=inputs.get(consumer)
            if target is None:
                issue('gap','Consumer pass has no prepared target input event',e)
            elif target.get('proposal_id')!=pid or target['payload'].get('phase')=='prefill':
                issue('violation','Consumer input proposal mismatch or prefill consumption',e)
            if pub is not None and target is not None:
                identity=pub['payload']['identity']
                if ('positions' in identity and target['payload'].get('positions', [])[1:] != identity['positions']):
                    issue('violation','Consumer positions differ from published proposal',e)
                prediction=predictions.get(pid)
                if (prediction is not None and prediction['time_domain']==e['time_domain']
                        and prediction['host_monotonic_ns']>=e['host_monotonic_ns']):
                    issue('violation','Prediction consumed before publication',e)
            if origin==consumer and origin is not None:
                issue('violation','Proposal consumed by its own origin forward',e)
            if pid not in predictions:
                issue('gap','Consumed prediction was never published',e)
        if kind=='prediction.publish' and origin in inputs and inputs[origin]['payload'].get('phase')=='prefill':
            issue('violation','Prefill-origin prediction entered normal Ridge publication',e)
        if kind=='prediction.publish' and origin is None:
            issue('gap','Published prediction has unresolved origin pass',e)
    return issues


def cell(value):
    return str(value).replace('|','\\|').replace('\n',' ')


def at(event):
    value=event.get('relative_ms')
    return f'+{value:.3f} ms' if value is not None else 'unavailable (clock uncertainty)'


def ref(e):
    return f"[{e['sequence']}](#e{e['sequence']})"


def table(headers, rows):
    return ['| '+' | '.join(headers)+' |','| '+' | '.join('---' for _ in headers)+' |']+['| '+' | '.join(cell(x) for x in row)+' |' for row in rows]+['']


def token_text(tokens, decoder):
    if not tokens: return '—'
    return ', '.join(f'{t} `{cell(decoder(t))}`' for t in tokens)


def report(events, issues, decoder=lambda t:'text unavailable', *, compact=False):
    if compact:
        return compact_report(events, issues, decoder)
    bytype=defaultdict(list); bypass=defaultdict(list); predictions={}
    for e in events:
        bytype[e['event_type']].append(e)
        if e.get('verification_pass_id'): bypass[e['verification_pass_id']].append(e)
        if e['event_type']=='prediction.publish': predictions[e['proposal_id']]=e
    transfers=bytype['transfer.enqueue']+bytype['transfer.sync.reserved']
    demands=bytype['cache.demand']; hits=Counter(e['payload']['state'] for e in demands)
    decisions=bytype['tokens.decision']; snapshots=[e for e in events if 'slots' in e['payload']]
    metadata=bytype['run.metadata']; complete=bytype['request.completed']
    consumed={e['proposal_id'] for e in bytype['prediction.consume']}
    completed={(e['producer_id'],e['transfer_id']) for e in events if e['event_type']=='transfer.sync.ready' or (e['event_type']=='cache.transition' and e['payload'].get('transition')=='completion_observed' and not e['payload'].get('failed'))}
    lines=['# Verify-Pass Residency execution report','',
        'Review guide: A ≈5 minutes · B ≈10 · C ≈25 · D ≈15 · E ≈5. Expand details as needed.', '',
        '[A. Run overview](#a-run-overview) · [B. Execution story](#b-execution-story) · [C. Layers](#c-layer-analysis) · [D. Transfers/cache](#d-transfers-and-cache) · [E. Findings](#e-findings-and-limitations)', '',
        'Terminology: **proposed** = draft output; **verified** = target forward inputs; **accepted** = sampler prefix; **emitted** = tokens retained after stopping. **LOADING hit** reserves ownership and may require a GPU dependency; it is not READY. Timings are host observations unless explicitly labeled CUDA elapsed.', '',
        '## A. Run overview','']
    if not consumed: lines += ['**NO RIDGE-GUIDED VERIFICATION OBSERVED.** Generated predictions may be unused; this run does not demonstrate guided execution.','']
    if any(e['event_type']=='trace.limit' for e in events): lines+=['**INCOMPLETE CAPTURE: a configured trace cap was reached.**','']
    if metadata:
        lines+=table(['Configuration','Value'], [(k,v) for k,v in metadata[0]['payload'].items()])
    if bytype['run.worker_metadata']:
        lines+=table(['Worker configuration','Observed value'],list(bytype['run.worker_metadata'][0]['payload'].items()))
    lines+=table(['Measure','Observed value'],[
        ('Final output', complete[-1]['payload'] if complete else 'unavailable'),
        ('Total request time',at(complete[-1]) if complete else 'unavailable'),
        ('Target passes',len(bytype['target.inputs'])),('Accepted speculative tokens',sum(e['payload']['accepted_length'] for e in decisions)),
        ('First rejections',sum(e['payload'].get('first_rejected_position') is not None for e in decisions)),
        ('Predictions published / consumed',f'{len(predictions)} / {len(consumed)}'),
        ('Submitted prefetch / mandatory transfers',dict(Counter(e['payload']['reason'] for e in transfers))),
        ('Enqueue-attempt payload bytes (not physical DMA measurement)',sum(e['payload']['bytes'] for e in transfers)),
        ('Observed completed payload bytes',sum(t['payload']['bytes'] for t in transfers if (t['producer_id'],t['transfer_id']) in completed)),
        ('Demand states',dict(hits)),('Cache misses',hits['ABSENT']),
        ('Evictions',sum(e['payload'].get('transition') in ('evict','sync.eviction') for e in snapshots)),
        ('Skipped candidates',len(bytype['prefetch.skipped'])),
        ('Duplicate / canceled / failed transitions',dict(Counter(e['payload']['transition'] for e in bytype['cache.transition'] if e['payload']['transition'] in ('duplicate','failed','canceled_before_submit')))),
        ('Validation',dict(Counter(i['level'] for i in issues)))])
    major=[e for e in events if e['event_type'] in ('request.submitted','request.engine_received','request.core_received','prompt.tokenization.start','prompt.tokenization.end','request.completed')]
    lines+=table(['Milestone','Relative time','UTC','Event'],[(e['event_type'],at(e),e['wall_time_utc'],ref(e)) for e in major])
    lines+=table(['Proposal','Origin pass','Actual consuming pass (resolved from consumption event)'],[(pid,e.get('origin_pass_id'),next((c.get('consumer_pass_id') for c in bytype['prediction.consume'] if c.get('proposal_id')==pid),None) or 'unconsumed') for pid,e in predictions.items()])
    lines+=['## B. Execution story','', 'Events follow actual producer order and the verified common clock. An unaligned producer is ordered for display only; no cross-domain duration is asserted. Drafting follows target sampling and prepares a later target pass.','']
    story=[e for e in events if e['event_type'].startswith(('request.','target.inputs','target.forward.','draft.','ridge.','prediction.','proposal.','tokens.'))]
    rows=[]
    for e in story:
        p=decision_payload(e, {x['verification_pass_id']:x for x in bytype['target.inputs']}) if e['event_type']=='tokens.decision' else e['payload']; kind=e['event_type']
        detail=''
        if kind=='draft.token': detail=f"Draft position {e.get('verification_position')}: "+token_text([e['token_id']],decoder)
        elif kind=='draft.proposed': detail='Proposed '+token_text(p['token_ids'],decoder)+('; prefill proposal may lack usable identity' if p.get('prefill') else '')
        elif kind=='proposal.publish': detail='Published for subsequent verification: '+token_text(p['identity']['tokens'],decoder)
        elif kind=='target.inputs': detail=f"{p['phase']}; target inputs {p.get('tokens')}; positions {p['positions']}"
        elif kind=='prediction.publish': detail='48-layer score rankings available; publication does not imply consumption'
        elif kind=='prediction.consume': detail='Matching prediction consumed once for this verification'
        elif kind=='prediction.discard': detail='Discarded: '+str(p.get('reason'))
        elif kind=='tokens.decision':
            rejected=p.get('first_rejected_position')
            rejected_token=p['proposals'][rejected] if rejected is not None else None
            detail=f"Accepted speculative tokens: {p.get('accepted_length', 'unavailable')}; accepted prefix {p.get('accepted_prefix', 'unavailable')}; first rejection {rejected}; rejected token {rejected_token}; discarded speculative suffix {p.get('discarded_suffix', 'unavailable')}; replacement {p.get('replacement')}; bonus {p.get('bonus')}; sampled tokens {p['sampled_tokens']}"
        elif kind=='tokens.emitted': detail='Emitted '+token_text(p['token_ids'],decoder)
        elif kind.endswith('.end'): detail=str(p)
        rows.append((ref(e),at(e),kind,e.get('verification_pass_id'),e.get('origin_pass_id'),e.get('proposal_id'),e.get('consumer_pass_id') or '— (no consumption assertion)',detail))
    lines+=table(['Event','Time','Boundary','Observed target pass','Origin pass','Proposal','Consumer known at event','Explanation'],rows)
    lines+=['## C. Layer analysis','', 'Each target pass has a 48-layer index. Missing measurements remain unavailable. Router rows are selections, while expert execution brackets cover grouped kernel submission. Display ranking ties use expert ID; scheduler selection uses its unchanged residency-aware tie-break.','']
    lines+=table(['Pass','Phase','Proposal'],[(f'[Pass {i+1}](#pass-{i+1})',e['payload']['phase'],e.get('proposal_id')) for i,e in enumerate(bytype['target.inputs'])])
    for pass_index,input_event in enumerate(bytype['target.inputs'],1):
        pid=input_event['verification_pass_id']; group=bypass[pid]; pe=predictions.get(input_event.get('proposal_id')); ranks=pe['payload']['rankings'] if pe else None
        lines += [f'<a id="pass-{pass_index}"></a>', f'### Pass {pid}', '', f"{input_event['payload']['phase']} at {at(input_event)} ({ref(input_event)}); proposal `{input_event.get('proposal_id')}`.", '']
        if pe:
            prediction_events=[e for e in events if e.get('proposal_id')==pe['proposal_id'] and e['event_type'].startswith(('ridge.','prediction.'))]
            lines+=table(['Prediction event','Time','Boundary','Measured details'],[(ref(e),at(e),e['event_type'],{k:v for k,v in e['payload'].items() if k!='rankings' and k!='identity'}) for e in prediction_events])
        summary=[]; details=[]
        for layer in range(48):
            le=[e for e in group if e.get('layer_id')==layer]
            starts=[e for e in le if e['event_type']=='moe.layer.start']; ends=[e for e in le if e['event_type']=='moe.layer.end']
            routes=[e for e in le if e['event_type']=='router.rows']; ds=[e for e in le if e['event_type']=='cache.demand']; ts=[e for e in le if e['event_type'] in ('transfer.enqueue','transfer.sync.reserved')]
            actual={x for e in routes for row in e['payload']['rows'] for x in row['experts']}; predicted={r['expert_id'] for r in ranks[layer]} if ranks else set()
            coverage=f'{len(actual & predicted)}/{len(actual)}' if ranks and actual else 'unavailable'
            waits=[e for e in le if e['event_type']=='demand.acquire.end']; hostwait=sum(e['payload'].get('host_duration_ns',0) for e in waits)/1e6
            summary.append((f'[Layer {layer}](#pass-{pass_index}-layer-{layer})',at(starts[0]) if starts else 'unavailable',at(ends[-1]) if ends else 'unavailable',len(actual),coverage,dict(Counter(e['payload']['state'] for e in ds)),len(ts),f'{hostwait:.3f}' if waits else 'unavailable'))
            details += [f'<a id="pass-{pass_index}-layer-{layer}"></a>', f'#### Layer {layer}', '']
            entry_snapshots=[e for e in le if e['event_type']=='cache.snapshot' and e['payload']['transition']=='moe.entry']
            if entry_snapshots:
                entry=entry_snapshots[0]
                details+=table(['Layer-entry state','Experts (layer, expert)','Snapshot'],[(state,[(s['layer_id'],s['expert_id']) for s in entry['payload']['slots'] if s['state']==state],ref(entry)) for state in ('READY','LOADING','RETIRING')])
            if ranks:
                details+=table(['Ridge rank','Expert','Score'],[(i+1,r['expert_id'],f"{r['score']:.7g}") for i,r in enumerate(ranks[layer])])
            else: details+=['Ridge ranking: unavailable for this pass (no matched prediction).','']
            details+=table(['Event','Input row','Absolute position','Token','Router experts (original order)','Prediction matches'],[(ref(e),r['row'],r['position'],token_text([r['token_id']],decoder) if r['token_id'] is not None else 'redacted/unavailable',r['experts'],[x for x in r['experts'] if x in predicted] if ranks else 'unavailable') for e in routes for r in e['payload']['rows']])
            relevant=[e for e in le if e['event_type'] in ('router.select.start','router.select.end','expert.execute.start','expert.execute.end','expert.group','cache.demand','transfer.enqueue','transfer.wait_dependency','admission.decision','demand.acquire.end','prefetch.skipped')]
            details+=table(['Event','Time','Action','Expert / slot','Details'],[(ref(e),at(e),e['event_type'],f"{e.get('expert_id')} / {e.get('cache_slot_id')}",e['payload']) for e in relevant])
        lines+=table(['Layer','Entry','Exit','Distinct actual','Ridge coverage','Demand states','Transfers','Host acquire bracket ms'],summary)+details
    # Preserve predictions with no associated target pass, including the final unused proposal.
    used_by_pass={e.get('proposal_id') for e in bytype['target.inputs']}
    for proposal,pe in predictions.items():
        if proposal not in used_by_pass:
            lines += [f'### Unverified prediction {proposal}', '', 'No target pass consumed this proposal during the capture.','']
            lines+=table(['Layer','Complete top-8 (expert: score)'],[(i,', '.join(f"{x['expert_id']}: {x['score']:.7g}" for x in row)) for i,row in enumerate(pe['payload']['rankings'])])
    lines+=['## D. Transfers and cache','', 'Transfer IDs are producer-local; combine them with producer ID when following ownership. Cache snapshots describe manager transitions, not continuous physical GPU occupancy. A retained predecessor can legally overlap the successor metadata for the same physical slot.','']
    ledger=[e for e in events if e['event_type'] in ('transfer.enqueue','transfer.sync.reserved','transfer.sync.ready','transfer.wait_dependency','admission.decision','prefetch.candidate','prefetch.skipped','cache.transition','cuda.duration')]
    lines+=['<details><summary>Complete chronological transfer, candidate, eviction, and CUDA duration ledger</summary>', '']
    lines+=table(['Event','Time','Action','Pass / layer','Expert / slot / transfer','Lifecycle detail'],[(ref(e),at(e),e['event_type'],f"{e.get('verification_pass_id')} / {e.get('layer_id')}",f"{e.get('expert_id')} / {e.get('cache_slot_id')} / {e.get('transfer_id')}",{k:v for k,v in e['payload'].items() if k!='slots'}) for e in ledger])
    lines+=['</details>','', '### Cache deltas','']; previous={}; deltas=[]
    for e in snapshots:
        producer=e['producer_id']; old=previous.get(producer,{})
        changed=[s for s in e['payload']['slots'] if s!=old.get(s['slot_id'])]
        deltas.append((ref(e),at(e),e['payload']['transition'],'; '.join(f"s{s['slot_id']}={s['state']} L{s.get('layer_id')}/E{s.get('expert_id')} g{s.get('generation')}" for s in changed) or 'ownership unchanged; metadata/protection boundary'))
        previous[producer]={s['slot_id']:s for s in e['payload']['slots']}
    lines+=table(['Event','Time','Transition','Changed slots'],deltas)
    if snapshots:
        for label,e in [('First observed',snapshots[0]),('Last observed (not necessarily request final)',snapshots[-1])]:
            lines += [f'### {label} residency','',f'Full machine-readable snapshot: {ref(e)}.','']
            lines+=table(['Slot','State','Layer','Expert','Generation','Predecessor'],[(s['slot_id'],s['state'],s.get('layer_id'),s.get('expert_id'),s.get('generation'),bool(s.get('predecessor'))) for s in e['payload']['slots']])
    lines+=['### Prefetch usefulness and expert reuse','']
    use_rows=[]
    expert_demands=defaultdict(list); expert_evictions=defaultdict(list)
    for e in events:
        key=(e['producer_id'],e.get('layer_id'),e.get('expert_id'))
        if e['event_type']=='cache.demand': expert_demands[key].append(e)
        if e['event_type']=='cache.transition' and e['payload']['transition']=='evict': expert_evictions[key].append(e)
    demand_sequences={k:[e['sequence'] for e in v] for k,v in expert_demands.items()}
    eviction_sequences={k:[e['sequence'] for e in v] for k,v in expert_evictions.items()}
    for t in transfers:
        key=(t['producer_id'],t.get('layer_id'),t.get('expert_id'))
        evictions=expert_evictions[key]; di=bisect_right(eviction_sequences.get(key,[]),t['sequence'])
        eviction=evictions[di] if di<len(evictions) else None
        ds=expert_demands[key]; di=bisect_right(demand_sequences.get(key,[]),t['sequence'])
        demand=ds[di] if di<len(ds) else None
        if demand and eviction and demand['sequence']>eviction['sequence']: demand=None
        status='demand observed' if demand else ('evicted without observed demand' if eviction else 'unused through capture end; future unknown')
        use_rows.append((ref(t),t['payload']['reason'],f"L{t.get('layer_id')}/E{t.get('expert_id')}",ref(demand) if demand else '—',demand['payload']['state'] if demand else '—',ref(eviction) if eviction else '—',status))
    lines+=table(['Prefetch observation','Count'], list(Counter(row[-1] for row in use_rows if row[1]=='speculative').items())+ [('First demand observed while LOADING',sum(row[1]=='speculative' and row[4]=='LOADING' for row in use_rows))])
    lines+=['A first demand while LOADING is an observed late arrival. It establishes a dependency; its critical-path cost is only known where a CUDA wait bracket was measured. Correct ranking overlap alone does not establish usefulness.','']
    lines+=table(['Load','Origin','Expert','First demand','State at demand','Eviction','Usefulness'],use_rows)
    reuse=defaultdict(set)
    for e in demands: reuse[(e['layer_id'],e['expert_id'])].add(e['verification_pass_id'])
    lines+=table(['Expert','Passes with demand'],[(str(k),sorted(v)) for k,v in reuse.items() if len(v)>1])
    lines+=['## E. Findings and limitations','', '### Critical-path observations','', 'Largest host brackets below are nested and must not be summed. Host enqueue duration is not GPU stall time. CUDA wait brackets measure stream elapsed time and can include scheduling gaps.','']
    stalls=sorted([e for e in events if e['event_type'].endswith('.end') and any(x in e['event_type'] for x in ('demand.acquire','predecessor_backpressure','predecessor_wait','synchronize','feature_conversion'))],key=lambda e:e['payload'].get('host_duration_ns',0),reverse=True)[:20]
    lines+=table(['Event','Boundary','Host elapsed ms','Interpretation'],[(ref(e),e['event_type'],f"{e['payload'].get('host_duration_ns',0)/1e6:.3f}",'observed host bracket; causal attribution limited to recorded dependencies') for e in stalls])
    lines+=['### Validation findings','']+table(['Class','Event','Finding'],[(i['level'],i['event_id'],i['message']) for i in issues])
    lines += ['### Measurement limits','',
        '- CUDA durations are timing-event stream brackets. Exact kernel start/end and absolute host-aligned GPU times are unavailable; no inferred GPU timestamp is presented as measured.',
        '- Completion timestamps mark when an existing poll observed completion. Physical completion may be earlier. No extra cache polling is introduced.',
        '- LOADING experts become safe on the compute stream after their recorded dependency; host-observed READY is a distinct transition.',
        '- Router timing brackets include submission and stream scheduling. Internal fused operations and per-position kernel timing are unavailable.',
        '- Proposed token values are observed at the existing batch readback; individual device proposal completion times are unavailable.',
        '- Full snapshots, payload serialization, and CUDA timing events perturb execution. Deep mode additionally clones routing weights and reads them back after the request.',
        '- Recorded collector time excludes payload construction and GPU perturbation; total instrumentation overhead requires an independently approved paired run.',
        '- This is an offline engine request. HTTP arrival/network latency is unavailable. Startup/profile activity is excluded.',
        '- Missing or cap-limited observations are gaps, not proof that work did not occur.', '', '### Event cross-reference index','']
    lines+=['<details><summary>Stable event IDs and sources</summary>','']
    lines+=table(['Anchor','Event ID','Time','Type','Source'],[(f'<a id="e{e["sequence"]}"></a>{e["sequence"]}',e['event_id'],at(e),e['event_type'],e['source']) for e in events])
    lines+=['</details>','']
    return '\n'.join(lines)


def finalize(directory, decoder=lambda t:'text unavailable', *, output_directory=None):
    directory=Path(directory)
    records=[]
    for path in sorted(directory.glob('producer-*.jsonl')):
        with path.open() as stream:
            records.extend(json.loads(line) for line in stream if line.strip())
    events=merge(records)
    directory = Path(output_directory) if output_directory is not None else directory
    directory.mkdir(parents=True, exist_ok=True)
    draft_proposals={e.get('parent_operation_id'):e['proposal_id'] for e in events if e['event_type']=='proposal.publish' and e.get('parent_operation_id')}
    operation_parents={e['operation_id']:e.get('parent_operation_id') for e in events if e.get('operation_id') and e['event_type'].endswith('.start')}
    for e in events:
        if e['event_type'].startswith(('draft.','ridge.feature.')):
            op=e.get('operation_id') or e.get('parent_operation_id')
            visited=set()
            while op and op not in visited:
                visited.add(op)
                if op in draft_proposals:
                    e['proposal_id']=draft_proposals[op]
                    e['proposal_correlation']='explicit draft-operation publication linkage'
                    break
                op=operation_parents.get(op)
        p=e['payload']
        if e['event_type']=='router.rows':
            for row in p['rows']:
                row['token_text']=decoder(row['token_id']) if row['token_id'] is not None else '[redacted/unavailable]'
        token_fields=('token_ids','sampled_tokens','accepted_prefix','discarded_suffix','proposals')
        for field in token_fields:
            if field in p and isinstance(p[field],list) and all(isinstance(t,int) for t in p[field]):
                p[field+'_decoded']=[decoder(t) for t in p[field]]
        if e.get('token_id') is not None:
            p['token_text']=decoder(e['token_id'])
    issues=validate(events)
    with (directory/'execution_trace.jsonl').open('x') as stream:
        for event in events: stream.write(json.dumps(event,allow_nan=False)+'\n')
    (directory/'execution_report.md').write_text(report(events,issues,decoder))
    return events,issues


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description='Validate a saved execution trace without CUDA or vLLM')
    p.add_argument('--trace',type=Path,required=True)
    args=p.parse_args()
    findings=validate([json.loads(line) for line in args.trace.read_text().splitlines() if line])
    print(json.dumps(findings,indent=2))
    raise SystemExit(1 if any(i['level']=='violation' for i in findings) else 0)


def compact_report(events, issues, decoder):
    """Bounded review surface; full low-level evidence remains in JSONL."""
    inputs={e['verification_pass_id']:e for e in events if e['event_type']=='target.inputs'}
    counts=Counter(e['event_type'] for e in events)
    lines=['# Offline execution correctness audit', '',
        '**Incomplete capture:** frontend submission/completion and run metadata are missing.', '',
        'Scheduler -1 values are placeholders, not proposed token values. Decision interpretations below use earlier same-pass target inputs; original payloads remain unchanged in JSONL.', '',
        'Times below are recorded host monotonic nanoseconds, not request-relative or GPU timestamps. Draft publication in an origin pass prepares a later consumer pass. Scheduler decision recording occurs after drafting, so recording order is not the sampling computation order.', '',
        f"Events: {len(events)}; target passes: {len(inputs)}; Ridge published/consumed: {counts['prediction.publish']}/{counts['prediction.consume']}.", '',
        'Emitted text: '+repr(''.join(decoder(t) for e in events if e['event_type']=='tokens.emitted' for t in e['payload']['token_ids']))+'. Frontend final output is unavailable.', '']
    rows=[]
    for pid,target in inputs.items():
        group=[e for e in events if e.get('verification_pass_id')==pid]
        decision=next((e for e in group if e['event_type']=='tokens.decision'),None)
        p=decision_payload(decision,inputs) if decision else {}
        drafts=[e for e in events if e.get('origin_pass_id')==pid and e['event_type']=='draft.proposed']
        consume=[e for e in group if e['event_type']=='prediction.consume']
        emitted=[t for e in group if e['event_type']=='tokens.emitted' for t in e['payload']['token_ids']]
        rows.append((pid,target['payload']['positions'],target['payload']['tokens'],target.get('proposal_id'),[e['payload']['token_ids'] for e in drafts],len(consume),p.get('accepted_length'),p.get('sampled_tokens'),emitted))
    lines+=table(['Pass','Input positions','Input IDs','Input proposal','Draft generated for later pass','Ridge consumed','Accepted count','Sampled IDs before stop','Emitted IDs'],rows)
    selected={'request.scheduled','target.inputs','draft.proposed','proposal.publish','prediction.publish','proposal.matched','prediction.consume','tokens.decision','tokens.emitted'}
    lines+=['## Causal evidence','']+table(['Event ID','Host ns','UTC','Type','Pass','Origin','Consumer','Proposal','Payload'],[(e['event_id'],e['host_monotonic_ns'],e['wall_time_utc'],e['event_type'],e.get('verification_pass_id'),e.get('origin_pass_id'),e.get('consumer_pass_id'),e.get('proposal_id'),decision_payload(e,inputs) if e['event_type']=='tokens.decision' else {k:v for k,v in e['payload'].items() if k!='rankings'}) for e in events if e['event_type'] in selected])
    transitions=Counter(e['payload']['transition'] for e in events if e['event_type']=='cache.transition')
    lines+=['## Cache and timing limits','',str(dict(transitions)), '',
        f"{counts['router.rows']} router observations were captured. Cache transition timestamps are host observations; completion polls can lag physical completion. Transfer enqueue counts and payload bytes do not measure physical DMA bandwidth. LOADING demand establishes a dependency and does not prove a critical-path stall. Host and CUDA brackets are nested and must not be summed. Last observed residency is not a proven final snapshot.", '',
        'Full rankings, routing, slot transitions and CUDA brackets are retained in execution_trace.jsonl. This report omits the repeated low-level ledger and event index for bounded human review.', '', '## Validation','']
    lines+=table(['Class','Event','Finding'],[(i['level'],i.get('event_id'),i['message']) for i in issues])
    return '\n'.join(lines)
