"""Offline C4F validation and per-request summaries. No GPU/model initialization."""
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from residency.async_benchmark import analyze,validate,work,plan
from residency.capacity_sweep import validate as capacity_validate


def main(root):
    manifest=plan(root);stats=analyze(root)
    compact=[];cache_sets={};warmups=[];reference=None
    for mode in ('sync','async'):
        rows=[json.loads(line) for line in (root/mode/'all_requests.jsonl').read_text().splitlines()]
        assert len(rows)==22
        assert sum(row['kind']=='measured' for row in rows)==10
        pointers=rows[0]['diagnostics']['measurement']['execution']['cache_pointers']
        provenance=json.loads((root/mode/'provenance.json').read_text())
        assert provenance['vllm_commit'].startswith('8f444cc')
        for row in rows:
            d=row['diagnostics'];e=d['measurement']['execution']
            assert e['cache_pointers']==pointers
            if row['kind']=='warmup':warmups.append(row);continue
            validate(row,reference)
            capacity_validate(dict(row,mode=row['guidance'],diagnostics=d['measurement']),64)
            if reference is None:reference=row
            if row['kind']!='measured':continue
            assert len(row['start']['resident_keys'])==64
            cache_hash=hashlib.sha256(json.dumps(row['start']['resident_keys']).encode()).hexdigest()
            label=('A' if row['guidance']=='demand' else 'C') if mode=='sync' else ('B' if row['guidance']=='demand' else 'D')
            cache_sets.setdefault(label,set()).add(cache_hash)
            life=d['transfer']['state'];start=row['start']['state']
            observed=None
            if life:
                delta={k:v-start['counts'].get(k,0) for k,v in life['counts'].items()}
                assert delta['submitted']==delta['completed']==e['cache_loads']
                assert delta['evicted']==e['cache_evictions']
                assert delta['acquired']==delta['readers_completed']==e['cache_hits']+e['cache_misses']
                observed={key:delta.get(key,0) for key in ('ready_hits','in_flight_hits','dependency_acquisitions')}
            m=e['scheduler'];counts=e['load_lifecycle']['counts']
            prediction=d['measurement'].get('prediction',{}).get('stats',{})
            compact.append(dict(configuration=label,repeat=row['repeat'],timing=row['timing'],
                mandatory_loads=m['mandatory_loads'],speculative_loads=m['speculative_loads'],
                mandatory_bytes=m['mandatory_bytes'],speculative_bytes=m['speculative_bytes'],
                cache_hits=e['cache_hits'],evictions=e['cache_evictions'],
                unused_speculative_new_cohort=counts['speculative_never_used_so_far'],
                unique_speculative_used=counts['speculative_unique_used'],
                carried_speculative_first_used=counts.get('carried_speculative_first_used',0),
                repeat_speculative_admissions=counts.get('repeated_speculative_admissions',0),
                backend_readiness_observations=observed,
                predictor_ns=sum(prediction.get(k,0) for k in ('feature_copy_ns','preprocessing_ns','projection_ns')),
                scheduler_control_ns=m['planning_control_ns'],
                mandatory_admission_host_ns=m['mandatory_admission_ns'],
                speculative_admission_host_ns=m['speculative_admission_ns'],
                release_host_ns=m['release_wait_ns'],ready_host_ns=m['demand_ready_wait_ns'],
                sync_transfer_host_timing=e['transfer_timing'] if mode=='sync' else None,
                peak_occupancy=e['peak_occupancy'],start_cache_hash=cache_hash,
                peak_outstanding_transfers=None,fifo_backlog=None,ready_cache_hit_split=None,
                exact_async_blocking_wait_time=None))
    for row in warmups:
        assert row['token_ids']==warmups[0]['token_ids'] and work(row)==work(warmups[0])
    assert len(compact)==20
    for comparison in stats['comparisons']:
        stats['comparisons'][comparison]['within_startup_paired']=comparison in ('C_vs_A','D_vs_B')
    audit=dict(passed=True,requests=44,measured=20,warmups=4,primers=20,
        cache_hashes={key:sorted(value) for key,value in cache_sets.items()},
        identical_cache_sets_by_transfer_mode={key:cache_sets[a]==cache_sets[b] for key,a,b in
            (('demand','A','B'),('guided','C','D'))},
        same_cache_set_across_policies=cache_sets['A']==cache_sets['C'],
        notes=['Peaks/FIFO and ready-cache-hit split unavailable with heavy async collector disabled',
               'Backend readiness observations include new misses',
               'Async admission host time includes enqueue/bookkeeping and possible selected-slot blocking',
               'Warmup/primer/reset/diagnostic time is excluded from request latency'])
    (root/'correctness.json').write_text(json.dumps(audit,indent=2)+'\n')
    (root/'per_request_metrics.json').write_text(json.dumps(compact,indent=2)+'\n')
    (root/'statistics.json').write_text(json.dumps(stats,indent=2)+'\n')
    lines=['| Configuration | Median ms | Mean ms | SD ms | Min ms | Max ms | Individual ms |',
           '|---|---:|---:|---:|---:|---:|---|']
    for label,s in stats['groups'].items():
        lines.append(f"| {label} | {s['median_ms']:.3f} | {s['mean_ms']:.3f} | {s['stdev_ms']:.3f} | {s['min_ms']:.3f} | {s['max_ms']:.3f} | "+', '.join(f'{v:.3f}' for v in s['latency_ms'])+' |')
    (root/'comparison.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(audit,indent=2));print('\n'.join(lines))

if __name__=='__main__':main(Path(sys.argv[1]))
