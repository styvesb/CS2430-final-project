"""Offline C4E saved-results invariants; no torch/CUDA or model loading."""
import argparse
import json
from pathlib import Path


def validate(root):
    sync=json.loads((root/'sync/requests.json').read_text())
    asynchronous=json.loads((root/'async/requests.json').read_text())
    assert json.loads((root/'async/summary.json').read_text())['async_at_construction']
    assert sync['demand']['diagnostics']['execution']['cache_pointers']==sync['guided']['diagnostics']['execution']['cache_pointers']
    pointers=asynchronous['demand']['diagnostics']['execution']['cache_pointers']
    rows={}
    for label,record in asynchronous.items():
        guidance=label.split('_')[0];reference=sync[guidance]
        assert record['generation']['token_ids']==reference['generation']['token_ids']
        assert len(record['generation']['token_ids'])==24
        d=record['diagnostics'];e=d['execution'];m=e['scheduler']
        for k in ('proposals','proposed_tokens','verifications','verified_tokens','accepted_tokens'):
            assert d['speculation'][k]==reference['diagnostics']['speculation'][k]
        for key in ('cache_loads','cache_hits','cache_misses','cache_evictions'):
            assert e[key]==reference['diagnostics']['execution'][key]
        assert e['cache_pointers']==pointers and e['cache_allocated_bytes']==603979776
        assert e['cache_capacity']==64 and e['peak_occupancy']<=64
        assert d['cpu_parameters']==96 and d['gpu_expert_parameter_bytes']==0
        life=e['async_lifecycle']
        assert life['pending']==life['readers']==life['retained_predecessors']==0
        assert life['counts']['submitted']==life['counts']['completed']
        metrics=e['async_metrics'];start=record['start_snapshot']['metrics']
        delta={k:v-start['counts'].get(k,0) for k,v in metrics['counts'].items() if not k.startswith('peak')}
        gpu={k:v-start['gpu_bracket_ns'].get(k,0) for k,v in metrics['gpu_bracket_ns'].items()}
        assert metrics['outstanding']==0 and metrics['retained_records']<=64
        assert metrics['counts']['peak_pending']<=128
        assert metrics['counts']['peak_pending_bytes']==metrics['counts']['peak_pending']*9437184
        assert delta.get('cuda_failures',0)==delta.get('dropped_wait_timing_samples',0)==0
        for origin in ('mandatory','speculative'):
            assert delta.get(origin+'_submitted',0)==delta.get(origin+'_completed',0)==m[origin+'_loads']
            assert m[origin+'_bytes']==m[origin+'_loads']*9437184
        used=delta.get('speculative_first_demand_ready',0)+delta.get('speculative_first_demand_pending',0)
        unused=delta.get('speculative_evicted_never_used',0)+metrics['speculative_resident_never_used']
        assert used+unused==m['speculative_loads']
        assert e['cache_misses']==m['mandatory_loads']
        assert all(value>=0 for value in gpu.values())
        max_start=max((p['pass_id'] for p in start['pass_samples']),default=-1)
        samples=[p for p in metrics['pass_samples'] if p['pass_id']>max_start]
        rows[label]=dict(counts=delta,gpu_bracket_ns=gpu,
            speculative_used=used,speculative_unused=unused,pass_samples=samples,
            lifetime_peak_pending=metrics['counts']['peak_pending'],
            scheduler=m,cache_hits=e['cache_hits'],cache_evictions=e['cache_evictions'])
    for mode in ('demand','guided'):
        trace=json.loads((root/(mode+'_overlap.json')).read_text())
        loads=rows[mode+'_profile']['counts']
        assert trace['trace_linking_complete']
        for origin in ('mandatory','speculative'):
            assert trace['origins'][origin]['copy_events']==2*loads.get(origin+'_submitted',0)
    return dict(passed=True,requests=rows,limitations=[
        'Ready/in-flight backend observations include new misses, not only cache hits',
        'Counter deltas exclude drained resets; peaks are lifetime values',
        'GPU brackets include issue gaps; observed-completion host time includes poll delay',
        'Profiler timing is not normal request latency',
        'FIFO association is not a counterfactual causal measurement'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    a=p.parse_args();result=validate(a.root)
    (a.root/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print('All saved-result invariants passed')
