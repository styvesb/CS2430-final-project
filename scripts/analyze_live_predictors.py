"""Analyze only correctness-accepted live results; no GPU or model execution."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
import hashlib

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from residency.live_predictor_benchmark import validate,PRIMARY,SECONDARY
from residency.live_predictors import valid_decisions


def checked(row,reference=None):
    validate(row,reference)
    audit=row['diagnostics']['audit']
    if audit is not None:
        digest=hashlib.sha256(json.dumps(audit['route_blocks'],separators=(',',':')).encode()).hexdigest()
        assert digest==audit['native_routes_sha256'],'Stored route blocks/hash differ'
    e=row['diagnostics']['execution']
    assert e['cache_pointers']==row['setup']['pointers'],'Cache storage changed'
    counts=e['async_lifecycle']['counts']
    assert counts.get('submitted',0)==counts.get('completed',0),'Incomplete copies after drain'
    if row['policy']!='demand':
        d=row['diagnostics'];supported=d['matching_proposals']
        verifications=d['speculation']['verifications']
        forwards=e['load_lifecycle']['counts']['completed_passes']
        expected={key:value for key,value in [('prefill',forwards-verifications),
            ('missing_or_mismatched_prediction',verifications-supported)] if value}
        assert e['fallback_reasons']==expected,f"Unexpected fallback: {e['fallback_reasons']} vs {expected}"


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def paired(rows,reference):
    a={(r['prompt_id'],r['repeat']):r for r in rows}
    b={(r['prompt_id'],r['repeat']):r for r in reference}
    keys=sorted(set(a)&set(b))
    if not keys:return None
    prompts=sorted({k[0] for k in keys})
    aa=[];bb=[];pairs=[]
    for prompt in prompts:
        subset=[k for k in keys if k[0]==prompt]
        av=[a[k]['timing']['amortized_decode_ms_per_token_after_first'] for k in subset]
        bv=[b[k]['timing']['amortized_decode_ms_per_token_after_first'] for k in subset]
        aa.append(sum(av));bb.append(sum(bv))
        pairs += [dict(prompt_id=k[0],repeat=k[1],change_pct=100*(v/w-1)) for k,v,w in zip(subset,av,bv)]
    aa,bb=np.array(aa),np.array(bb)
    picks=np.random.default_rng(2430).integers(0,len(prompts),(4000,len(prompts)))
    changes=100*(aa[picks].sum(1)/bb[picks].sum(1)-1)
    return dict(change_pct=float(100*(aa.sum()/bb.sum()-1)),
        ci95_pct=np.quantile(changes,[.025,.975]).tolist(),pairs=pairs,n_pairs=len(keys),
        prompts=len(prompts),bootstrap='4000 paired whole-prompt resamples, keeping all repetitions',seed=2430)


def summarize(rows,diagnostics):
    times=[r['timing']['amortized_decode_ms_per_token_after_first'] for r in rows]
    counters=[];host=[]
    for row in rows:
        d=row['diagnostics'];e=d['execution'];s=e['scheduler'];life=e['load_lifecycle']['counts']
        p=d.get('prediction',{}).get('stats',{})
        counters.append(dict(h2d_bytes=s['speculative_bytes']+s['mandatory_bytes'],
            speculative_bytes=s['speculative_bytes'],mandatory_bytes=s['mandatory_bytes'],
            unused_prefetch_bytes=life.get('speculative_never_used_so_far',0)*9437184,
            mandatory_loads=s['mandatory_loads'],speculative_loads=s['speculative_loads'],
            used_prefetches=life.get('speculative_unique_used',0),
            predictor_host_enqueue_ms=p.get('projection_ns',0)/1e6,
            predictor_score_readback_ms=p.get('score_readback_ns',0)/1e6,
            early_scheduling_ms=p.get('early_scheduling_ns',0)/1e6,
            scheduler_planning_control_ms=s.get('planning_control_ns',0)/1e6,
            scheduler_planning_and_admission_ms=s.get('planning_admission_ns',0)/1e6,
            native_demand_acquire_host_ms=s.get('demand_ready_wait_ns',0)/1e6))
    residuals=[];degrees=0
    for prompt in {r['prompt_id'] for r in rows}:
        values=[r['timing']['amortized_decode_ms_per_token_after_first'] for r in rows if r['prompt_id']==prompt]
        if len(values)>1:
            residuals.extend((x-statistics.mean(values))**2 for x in values);degrees+=len(values)-1
    result=dict(runs=len(rows),prompts=len({r['prompt_id'] for r in rows}),
        emitted_tokens=sum(len(r['token_ids']) for r in rows),
        mean_decode_ms_per_token=statistics.mean(times),median_decode_ms_per_token=statistics.median(times),
        stdev_decode_ms_per_token=statistics.stdev(times) if len(times)>1 else None,
        pooled_within_prompt_repeat_sd_ms=(sum(residuals)/degrees)**.5 if degrees else None,
        pure_exposed_expert_loading_ms=None,
        pure_exposed_loading_unavailable_reason='Existing GPU event-wait brackets include CPU enqueue gaps; a causal critical-path loading decomposition is not retained.',
        min_decode_ms_per_token=min(times),max_decode_ms_per_token=max(times),
        decode_tokens_per_second=1000/statistics.mean(times),
        request_tokens_per_second=sum(len(r['token_ids']) for r in rows)/sum(r['timing']['request_latency_ms']/1000 for r in rows),
        mean_ttft_ms=statistics.mean(r['timing']['ttft_ms'] for r in rows),
        mean_request_ms=statistics.mean(r['timing']['request_latency_ms'] for r in rows),
        mean_request_counters={k:statistics.mean(c[k] for c in counters) for k in counters[0]})
    diagnostic_counts=CounterDict()
    for row in diagnostics:
        d=row['diagnostics'];audit=d['audit'];metrics=d['execution']['async_metrics']
        valid_ready=audit.get('readiness_instrumentation')=='state_or_event_v2'
        uses={u['load_id']:u for u in audit['first_use']}
        for load in audit['loads']:
            use=uses.get(load['load_id'])
            if load['origin']=='speculative':
                diagnostic_counts.add('prefetch_copies',1)
                diagnostic_counts.add('prefetch_used',use is not None)
                if valid_ready and use is not None:
                    diagnostic_counts.add('prefetch_host_readiness_used',1)
                    diagnostic_counts.add('prefetch_ready_at_first_host_demand',use['ready_at_host_demand'])
            if load['stage'] in ('p6','p6_selected'):
                diagnostic_counts.add('p6_stage_copies',1)
                index=load.get('refinement')
                choices=({tuple(k) for k in audit['refinements'][index]['extra_requested']}
                         if index is not None and 0<=index<len(audit['refinements']) else set())
                if tuple(load['key']) in choices:
                    diagnostic_counts.add('p6_extra_copies',1)
                    diagnostic_counts.add('p6_extra_used',use is not None)
                    if valid_ready:
                        diagnostic_counts.add('p6_extra_ready_on_first_demand',use is not None and use['ready_at_host_demand'])
                    else:diagnostic_counts.add('p6_extra_readiness_unknown',1)
        diagnostic_counts.add('p6_extra_requested',sum(len(r['extra_requested']) for r in audit['refinements']))
        diagnostic_counts.add('first_demands',len(uses))
        if valid_ready:diagnostic_counts.add('ready_on_first_demand',sum(u['ready_at_host_demand'] for u in uses.values()))
        else:diagnostic_counts.add('custom_readiness_invalid_requests',1)
        if metrics:
            for key in ('ready_hits','in_flight_hits','speculative_first_demand_ready','speculative_first_demand_pending'):
                diagnostic_counts.add(key,metrics['counts'].get(key,0))
            diagnostic_counts.add('gpu_wait_bracket_ns',metrics['gpu_bracket_ns'].get('compute_ready_wait_bracket',0))
            diagnostic_counts.add('gpu_copy_bracket_ns',metrics['gpu_bracket_ns'].get('copy_bracket',0))
        for key,value in d.get('prediction',{}).get('gpu_diagnostic_ns',{}).items():
            diagnostic_counts.add('predictor_gpu_'+key+'_ns',value)
            ps=d['prediction']['stats']
            calls=(len(audit['refinements']) if key=='p6' else
                   ps['early_predictions'] if key in ('p1','p2') else ps['predictions'])
            diagnostic_counts.add('predictor_gpu_'+key+'_calls',calls)
    result['diagnostic_requests']=len(diagnostics)
    result['diagnostic_totals']=dict(diagnostic_counts)
    return result


class CounterDict(dict):
    def add(self,key,value):self[key]=self.get(key,0)+value


def interpretation(groups):
    lines=['## Measured interpretation','']
    for slots in (8,64):
        selected={p:groups.get(f'{slots}/{p}') for p in PRIMARY+SECONDARY}
        if not all(selected[p] and selected[p]['complete'] for p in PRIMARY):continue
        d,r,m,u=(selected[p] for p in PRIMARY)
        c=u['mean_request_counters']
        changes=u['paired']
        lo,hi=changes['demand']['ci95_pct']
        lines += [f"At **{slots} global slots**, the union residual MLP changes decode latency by "
            f"**{changes['ridge']['change_pct']:+.2f}% vs Ridge**, **{changes['mlp']['change_pct']:+.2f}% vs small MLP**, "
            f"and **{changes['demand']['change_pct']:+.2f}% vs demand/LRU** (the latter's 95% interval: [{lo:+.2f}%, {hi:+.2f}%]). "
            + ('Its difference from demand/LRU is inconclusive on these prompts.' if lo<=0<=hi else
               'The interval is conditional on this ten-prompt workload; it is not a broad deployment guarantee.'),'']
        dc,rc,mc=(x['mean_request_counters'] for x in (d,r,m))
        lines += [f"Mean expert payload per request is {c['h2d_bytes']/2**30:.3f} GiB for the union MLP, "
            f"versus {rc['h2d_bytes']/2**30:.3f} for Ridge, {mc['h2d_bytes']/2**30:.3f} for the small MLP, "
            f"and {dc['h2d_bytes']/2**30:.3f} for demand/LRU. Unused speculative payload is "
            f"{c['unused_prefetch_bytes']/2**30:.3f} GiB for the union MLP versus "
            f"{rc['unused_prefetch_bytes']/2**30:.3f}/{mc['unused_prefetch_bytes']/2**30:.3f} GiB for Ridge/small MLP. "
            f"Its scheduling/control cost is {c['scheduler_planning_control_ms']:.1f} ms/request "
            f"versus {dc['scheduler_planning_control_ms']:.1f} for demand/LRU. "
            'These measured transfer and control costs help explain why a better readout need not beat demand-only. '
            'They are associations, not an additive causal decomposition of decode time.','']
        a,b,z=(selected[p] for p in SECONDARY)
        if a and b and a['complete'] and b['complete']:
            q=a['paired']['p2'];lo,hi=q['ci95_pct']
            ac,bc=a['mean_request_counters'],b['mean_request_counters']
            lines += [f"P1 vs P2: **{q['change_pct']:+.2f}%** decode latency, 95% interval [{lo:+.2f}%, {hi:+.2f}%]. "
                f"Payload is {ac['h2d_bytes']/2**30:.3f} versus {bc['h2d_bytes']/2**30:.3f} GiB/request. "
                + ('P1\u2019s smaller head did not offset its transfer/scheduling outcome here.' if lo>0 else
                   'A clear P1 advantage is not established.' if lo<=0<=hi else
                   'P1 has a measured advantage under this matched early policy.'),'']
        if z and b and z['complete'] and b['complete']:
            q=z['paired']['p2'];lo,hi=q['ci95_pct'];v=z['diagnostic_totals']
            unknown=v.get('p6_extra_readiness_unknown',0)
            readiness='awaiting corrected diagnostic recovery' if unknown else str(v.get('p6_extra_ready_on_first_demand',0))
            lines += [f"P2+P6 vs P2: **{q['change_pct']:+.2f}%**, 95% interval [{lo:+.2f}%, {hi:+.2f}%]. "
                + ('The late refinement has no clear latency benefit on these prompts. ' if lo<=0<=hi else '')
                + f"In separate diagnostics, P6 introduced {v.get('p6_extra_copies',0)} new-selection copy admissions; "
                f"{v.get('p6_extra_used',0)} were ever used and {readiness} were ready at first host demand. "
                'These are physical load instances, not just expert-score changes; replacement of other prefetch choices '
                'means they are not all net additional bytes.','']
    return lines


def analyze(root):
    manifest=json.loads((root/'manifest.json').read_text())
    summaries={};failures={};headline=[];controls={};checked_native=0;checked_headlines=0
    for slots in (8,64):
        out=root/f'slots{slots}'
        rows=read(out/'measured.jsonl')
        all_rows=read(out/'requests.jsonl')
        refs={r['prompt_id']:r for r in all_rows if r['kind']=='correctness' and r['policy']=='demand'}
        controls[slots]=refs
        for row in rows:
            checked(row,refs[row['prompt_id']]);checked_headlines+=1
        for row in all_rows:
            if row['kind']=='correctness':
                checked(row,refs[row['prompt_id']]);checked_native+=1
        for policy in PRIMARY+SECONDARY:
            subset=[r for r in rows if r['policy']==policy]
            diagnostics=[r for r in all_rows if r['policy']==policy and r['kind']=='correctness']
            if slots==64 and policy in SECONDARY and (root/'readiness_recovery64/complete.json').exists():
                assert json.loads((root/'readiness_recovery64/complete.json').read_text())['passed']
                diagnostics=[r for r in read(root/'readiness_recovery64/requests.jsonl') if r['policy']==policy]
                checked_native+=len(diagnostics)
            # Recheck complete diagnostic equivalence before presenting timings.
            for row in diagnostics:checked(row,refs[row['prompt_id']])
            if not subset:continue
            result=summarize(subset,diagnostics)
            expected_keys={(p['id'],r) for p in manifest['prompts'] for r in range(manifest['repeats'])}
            result['complete']={(r['prompt_id'],r['repeat']) for r in subset}==expected_keys
            result['paired']={base:paired(subset,[r for r in rows if r['policy']==base]) for base in ('demand','ridge','mlp','p1','p2')}
            summaries[f'{slots}/{policy}']=result
            headline.append(dict(slots=slots,policy=policy,mean_decode_ms_per_token=result['mean_decode_ms_per_token'],
                decode_tokens_per_second=result['decode_tokens_per_second'],runs=result['runs'],emitted_tokens=result['emitted_tokens'],
                **{f'vs_{b}_pct':result['paired'][b]['change_pct'] if result['paired'][b] else None for b in ('demand','ridge','mlp')},
                **result['mean_request_counters']))
        for name in ('blocked.json','failure.json'):
            if (out/name).exists():failures[f'{slots}/{name}']=json.loads((out/name).read_text())
    cross={}
    for prompt in sorted(set(controls.get(8,{}))&set(controls.get(64,{}))):
        a,b=controls[8][prompt],controls[64][prompt]
        cross[prompt]=dict(tokens_equal=a['token_ids']==b['token_ids'],
            native_routes_equal=a['diagnostics']['audit']['native_routes_sha256']==b['diagnostics']['audit']['native_routes_sha256'],
            valid_decisions_equal=valid_decisions(a['diagnostics']['audit']['accepted'])==valid_decisions(b['diagnostics']['audit']['accepted']))
    (root/'correctness.json').write_text(json.dumps(dict(passed=True,
        checked_headline_runs=checked_headlines,checked_native_diagnostic_runs=checked_native,
        native_routes_checked_in='separate diagnostic runs; headline runs check emitted IDs and speculation counts',
        cross_budget_demand_controls=cross),indent=2)+'\n')
    (root/'summary.json').write_text(json.dumps(dict(groups=summaries,failures=failures,
        analyzer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
    snapshot=root/'source_snapshot/scripts/analyze_live_predictors.py'
    snapshot.parent.mkdir(parents=True,exist_ok=True);snapshot.write_bytes(Path(__file__).read_bytes())
    if headline:
        with (root/'comparison.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(headline[0]));writer.writeheader();writer.writerows(headline)
    lines=['# Live expert predictor comparison','',
        'Primary metric: frontend steady decode delivery time after the first emitted token, divided by the remaining emitted tokens. '
        'Each request generates 24 tokens; this is a short decode benchmark, not an asymptotic long-generation claim. '
        'Target Qwen3-30B-A3B BF16, EAGLE-3 draft, two speculative tokens, pinned vLLM 0.32.0 on the L40S. '
        'Native target execution is eager as required by the existing CPU-backed expert backend; the predictor alone uses CUDA Graph replay.','',
        '**Budget scope:** 8 or 64 global slots across all 48 MoE layers, at 9 MiB per slot (72/576 MiB total expert payload). '
        'K=8 predicted candidates per layer and four-layer lookahead are scheduling settings, not additional resident slots. '
        'All predictor modules stay allocated for every policy, including demand-only, so model allocation/KV capacity is matched.','',
        '**LRU equals demand-only here:** without prediction scores, the existing scheduler evicts the least recently used unlocked '
        'expert. The LRU row aliases the same measured control; it is not an independent repetition.','',
        f"Actual unique headline runs: **{sum(r['runs'] for r in headline)}**, emitting **{sum(r['emitted_tokens'] for r in headline)} tokens**. "
        'LRU aliases are excluded from these totals. Per-group counts below report the actual completed population; '
        'the planned complete group is ten prompts × three repetitions = 30 requests.','',
        '| Slots | Policy | Runs | Output tokens | Decode ms/token | Decode tokens/s | vs demand | vs Ridge | vs small MLP |',
        '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for slots in (8,64):
        for policy in (*PRIMARY,'lru',*SECONDARY):
            source='demand' if policy=='lru' else policy
            result=summaries.get(f'{slots}/{source}')
            if result is None:
                lines.append(f'| {slots} | {policy} | — | — | unavailable | — | — | — | — |');continue
            changes=[f"{result['paired'][b]['change_pct']:+.2f}%" if result['paired'][b] else '—' for b in ('demand','ridge','mlp')]
            lines.append(f"| {slots} | {policy} | {result['runs']} | {result['emitted_tokens']} | {result['mean_decode_ms_per_token']:.3f} | {result['decode_tokens_per_second']:.3f} | "+' | '.join(changes)+' |')
    lines+=['','Negative changes mean lower decode latency. Changes use paired prompt/repetition populations, comparing sums of decode time per token. '
            'Absolute values are means across runs. Primary policies are interleaved with one another; early policies are interleaved in a later phase. '
            'Cross-phase comparisons against primary controls can retain temporal drift despite matching prompts/repetitions.','',
            '## Paired uncertainty','']
    for slots in (8,64):
        available=[(name.split('/')[1],r) for name,r in summaries.items() if name.startswith(str(slots)+'/') and r['complete']]
        if available:
            fastest=min(available,key=lambda x:x[1]['mean_decode_ms_per_token'])
            lines += [f"Fastest measured at {slots} slots: **{fastest[0]}**, {fastest[1]['mean_decode_ms_per_token']:.3f} ms/token.",'']
        for policy,base in [('union_residual','ridge'),('union_residual','mlp'),('p1','p2'),('p2_p6','p2')]:
            result=summaries.get(f'{slots}/{policy}',{}).get('paired',{}).get(base)
            if result:
                lo,hi=result['ci95_pct']
                lines += [f"{slots} slots, {policy} vs {base}: **{result['change_pct']:+.2f}%**, paired whole-prompt bootstrap 95% interval [{lo:+.2f}%, {hi:+.2f}%].",'']
    lines += interpretation(summaries)
    lines += ['## Timing variability and complete-request throughput','',
        'Across-request SD includes prompt differences. Pooled within-prompt SD measures repeat variability after removing '
        'each prompt mean. Complete-request throughput includes TTFT and completion tail; the headline decode throughput excludes them.','',
        '| Slots | Policy | Across-request TPOT SD ms | Within-prompt repeat SD ms | Mean TTFT ms | Complete-request tokens/s |',
        '|---:|---|---:|---:|---:|---:|']
    for key,r in summaries.items():
        slots,policy=key.split('/')
        sd=r['pooled_within_prompt_repeat_sd_ms']
        within='—' if sd is None else f'{sd:.3f}'
        across='—' if r['stdev_decode_ms_per_token'] is None else f"{r['stdev_decode_ms_per_token']:.3f}"
        lines.append(f"| {slots} | {policy} | {across} | {within} | {r['mean_ttft_ms']:.2f} | {r['request_tokens_per_second']:.3f} |")
    lines += ['']
    lines += ['## Request transfer and overhead accounting','',
        'These headline counters include prefill as well as decode, and are means per request. GPU readiness/wait measurements below '
        'come only from separate diagnostic runs. Host enqueue/readback and scheduler intervals overlap and must not be added as independent costs.','',
        '| Slots | Policy | H2D GiB | Unused prefetch MiB | Mandatory loads | Spec loads | Predictor enqueue ms | Score readback ms | Planning/control ms |',
        '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for key,result in summaries.items():
        slots,policy=key.split('/');c=result['mean_request_counters']
        lines.append(f"| {slots} | {policy} | {c['h2d_bytes']/2**30:.3f} | {c['unused_prefetch_bytes']/2**20:.1f} | {c['mandatory_loads']:.1f} | {c['speculative_loads']:.1f} | {c['predictor_host_enqueue_ms']:.2f} | {c['predictor_score_readback_ms']:.2f} | {c['scheduler_planning_control_ms']:.2f} |")
    lines += ['','## Separate diagnostic readiness and refinement','',
        'The overall and prefetch readiness columns use the existing backend State.READY checks at acquisition, before the expert kernel. '
        'The P6 extra-copy column uses the corrected state-or-event check at first host demand. '
        'These are sufficient readiness conditions, not a GPU deadline oracle. Every kernel still waits on its required completion event. '
        'GPU compute-ready wait brackets measure event-wait intervals, including possible CPU enqueue gaps; they are not a pure causal '
        'end-to-end exposed-loading-time decomposition. That exact decomposition remains unavailable.','',
        '| Slots | Policy | Diagnostic requests | Ready at acquire/total | Prefetch ready at first acquire/used/copies | GPU ready-wait bracket ms/request | P6 extra ready/used/copied |',
        '|---:|---|---:|---|---|---:|---|']
    for key,result in summaries.items():
        slots,policy=key.split('/');d=result['diagnostic_totals'];n=result['diagnostic_requests']
        ready=d.get('ready_hits',0);total=ready+d.get('in_flight_hits',0)
        extra='unavailable' if d.get('p6_extra_readiness_unknown',0) else str(d.get('p6_extra_ready_on_first_demand',0))
        lines.append(f"| {slots} | {policy} | {n} | {ready}/{total} | {d.get('speculative_first_demand_ready',0)}/{d.get('prefetch_used',0)}/{d.get('prefetch_copies',0)} | {d.get('gpu_wait_bracket_ns',0)/1e6/max(n,1):.2f} | {extra}/{d.get('p6_extra_used',0)}/{d.get('p6_extra_copies',0)} |")
    lines += ['','Corrected first-host-demand readiness (an earlier boundary than acquisition):','',
              '| Slots | Policy | Ready / used prefetch copies |','|---:|---|---|']
    for group,result in summaries.items():
        slots,policy=group.split('/');d=result['diagnostic_totals']
        count=d.get('prefetch_host_readiness_used',0)
        value=(f"{d.get('prefetch_ready_at_first_host_demand',0)}/{count}" if count else
               'not available from original custom hook' if d.get('custom_readiness_invalid_requests') else '0/0')
        lines.append(f'| {slots} | {policy} | {value} |')
    lines += ['','## Live predictor GPU diagnostics','',
        'These are CUDA event brackets from separate diagnostic inference, including raw-input staging, normalization, '
        'head replay and output cloning. Subsequent probability aggregation and CPU score readback are outside these GPU brackets. '
        'They are distinct from offline isolated graph replay and from end-to-end decode time.','',
        '| Slots | Policy | Head | GPU µs/call | Calls | GPU ms/request |','|---:|---|---|---:|---:|---:|']
    for group,result in summaries.items():
        slots,policy=group.split('/');d=result['diagnostic_totals']
        for key in ('ridge','mlp','union_residual','p1','p2','p6'):
            total=d.get('predictor_gpu_'+key+'_ns',0);calls=d.get('predictor_gpu_'+key+'_calls',0)
            if calls:
                lines.append(f"| {slots} | {policy} | {key} | {total/1000/calls:.1f} | {calls} | {total/1e6/result['diagnostic_requests']:.3f} |")
    lines += ['','## Correctness and protocol','',
        'Before headline data, each policy is checked on all ten prompts against demand-only with complete native route blocks '
        'and sampled/accepted token decisions. Headline runs recheck generated tokens and proposal/acceptance counts. '
        'Event backend ownership, drainage, pending/readers, fixed pointers, global occupancy, transfer accounting and demand fallback '
        'remain checked. Detailed CUDA timing and route capture are disabled for headline requests.','',
        f"Independent analysis revalidated {checked_headlines} headline records and {checked_native} native-route diagnostic records, "
        'including recomputing route-block hashes. Cross-budget demand-control equality (tokens, valid decisions, native routes): '
        + (f"{sum(all(v.values()) for v in cross.values())}/{len(cross)} prompts." if cross else 'pending both budgets.')+' '
        'Machine-readable details are in correctness.json.','',
        'All policies start with an empty expert cache and prefix caching disabled. One 24-token warmup per policy follows diagnostic '
        'correctness checks. Policy order uses cyclic prompt/repetition rotations and reverses on odd repetitions. '
        'Three paired repetitions preserve the ten-prompt existing workload. No predictor was retrained.','',
        'P1 uses **p1_r96_bce**. P2 uses **p2_bce**. Each predicts after its corresponding draft forward and schedules a '
        'product-of-complements union using information available then. P2+P6 preserves that early path and refines candidate one '
        'with P6 after h2 arrives, retaining P2 for candidate two. No extra draft forward or target activation is used. '
        'refinements and load IDs in raw diagnostic records identify extra selected candidates, admitted copies and first-use readiness. '
        'The P6 extra-copy table counts only admitted keys newly selected by that refinement, not every copy issued during its scheduling call.','',
        'The primary `union_residual` policy uses **union_residual_rankloss/best.pt**. Ridge and small MLP use the '
        'full 1,463-request checkpoints from `vpr_prediction_scaling_20261106_v2/1463`. Both existing heads run on '
        'the GPU under the same readout integration; legacy CPU predictor timings are not reused as baselines. '
        'Exact copied checkpoint paths and content hashes are in manifest.json.','',
        'BF16 saved readout weights use FP32 normalization and the original float16 trace-rounding boundary. The existing CPU scheduler '
        'consumes a GPU-to-CPU score copy. This integration therefore includes score readback and Python scheduling cost; isolated '
        'graph timings from the offline study cannot be substituted for live timing.','',
        'The primary metric excludes TTFT/prefill and completion tail. Transfer counters and diagnostic wait brackets include the whole request. '
        'Ten prompts, short outputs, one GPU, one main initialization per capacity, unlocked clocks, and sequential capacity startups limit generalization. '
        'Bootstrap intervals resample whole prompts and retain their repetitions; they do not remove phase drift or diagnose causality.','',
        '## Engineering recovery','',
        'The superseded `live_predictors_20261128_v1` attempt is excluded. Its checker compared unused sampler-buffer columns, '
        'which can retain earlier values. Generated IDs, native route blocks, acceptance counts and every valid sampled token '
        'matched in those initial comparisons. The corrected check compares only accepted-prefix plus replacement/bonus IDs, '
        'preserves raw padding for audit, and has a regression test. The replacement matrix starts fresh; no first-attempt '
        'timings are reused.','',
        'A second diagnostic-only correction handles the backend clearing a completion event once its slot is READY. '
        'The initial custom readiness hook treated that cleared event as not ready; those custom booleans are invalid and are not used. '
        'The independent backend AsyncMetrics state checks were correct throughout and supply overall/prefetch acquisition readiness. '
        'The source amendment is saved in readiness_amendment.json. The 8-slot worker loads the corrected custom hook; '
        'supplemental 64-slot P1/P2/P2+P6 diagnostics in readiness_recovery64 supply first-host-demand and extra-copy readiness. No inference or headline '
        'policy path changed, and supplemental diagnostic timings never enter the latency comparison.','',
        '## Unavailable cases','',json.dumps(failures,indent=2) if failures else 'All requested policies completed. Pure causal exposed-loading time is unavailable; the event-wait brackets above include CPU enqueue gaps.','',
        '## Reproduction','', 'Run from `/home/ubuntu/cs2430-project` with a fresh output directory:', '', '```bash',
        '.venv-residency/bin/python -m residency.live_predictor_benchmark --prepare --output-dir experiments/live_predictors_REPRO',
        'OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 .venv-residency/bin/python -u -m residency.live_predictor_benchmark --output-dir experiments/live_predictors_REPRO',
        '# Optional: repeat the supplemental diagnostic pass used to repair historical 64-slot readiness logging.',
        'OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 .venv-residency/bin/python -m residency.live_readiness_recovery --output-dir experiments/live_predictors_REPRO',
        '.venv/bin/python scripts/analyze_live_predictors.py experiments/live_predictors_REPRO','```','',
        'Manifest, checkpoint copies and SHA-256 hashes, runtime patch against the pinned base, source snapshots, '
        'provenance, generations, raw requests, measured rows, and capacity logs are saved beside this report.']
    (root/'report.md').write_text('\n'.join(lines)+'\n')
    if all(summaries.get(f'{slots}/{policy}',{}).get('complete') for slots in (8,64) for policy in PRIMARY):
        plot(root,summaries)
    print(json.dumps({k:{'ms_per_token':v['mean_decode_ms_per_token'],'runs':v['runs']} for k,v in summaries.items()},indent=2))


def plot(root,groups):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained',sharex=True)
    for ax,slots in zip(axes,(8,64)):
        policies=[p for p in PRIMARY if p!='demand']
        estimates=[groups[f'{slots}/{p}']['paired']['demand'] for p in policies]
        means=np.array([e['change_pct'] for e in estimates])
        intervals=np.array([e['ci95_pct'] for e in estimates])
        ax.errorbar(means,np.arange(len(policies)),xerr=np.maximum(0,np.vstack((means-intervals[:,0],intervals[:,1]-means))),
                    fmt='o',capsize=4,color='#2563eb')
        ax.axvline(0,color='#667085',lw=1)
        ax.set_yticks(range(len(policies)),policies)
        ax.set_title(f'{slots} global slots')
        ax.set_xlabel('Paired decode latency change vs demand (%)')
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Live GPU inference; 95% intervals resample whole prompts')
    fig.savefig(root/'comparison.png',dpi=180)
    fig.savefig(root/'comparison.pdf')
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('root',type=Path)
    analyze(parser.parse_args().root)
