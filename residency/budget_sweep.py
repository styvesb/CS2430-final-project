"""Explicit versioned K=0,2,4,6,8 pilot protocol; GPU execution requires approval."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from .performance_eval import prepare, load_plan, evaluate
from .measurement import audit_accounting

BUDGETS=(0,2,4,6,8)


def prepare_plans(output):
    output.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        prepare(Path(tmp)/'base',pilot=True)
        base=load_plan(Path(tmp)/'base'/'manifest.json')
    plans={}
    for label,k in [('smoke',2)]+[(f'k{k}',k) for k in BUDGETS]:
        manifest=dict(base,protocol='budget-smoke-v1' if label=='smoke' else 'budget-sweep-v1',
                      modes=['guided'],top_k=k)
        if label=='smoke':manifest.update(cache_states=['cold'],max_tokens=12)
        path=output/(label+'.v1.json')
        path.write_text(json.dumps(manifest,indent=2)+'\n')
        load_plan(path)
        plans[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    (output/'index.json').write_text(json.dumps(plans,indent=2)+'\n')


def records(path):
    return [json.loads(line) for line in (path/'requests.jsonl').read_text().splitlines()]


def validate(row,k):
    d=row['diagnostics']; e=d['execution']; c=e['load_lifecycle']['counts']; s=e['scheduler']
    audit_accounting(e,9437184)
    assert e['prefetch_budget']==e['active_prefetch_budget']==k
    assert d['cache_bytes']==75497472 and d['expert_gpu_bytes']==0 and d['layers']==list(range(48))
    assert c['completed_passes']>0 and c.get('aborted_passes',0)==0
    assert c.get('speculative_loads',0)==sum(c.get(key,0) for key in
        ('speculative_evicted_used','speculative_evicted_never_used','speculative_resident_used','speculative_resident_never_used'))
    assert c['carried_loads']+e['cache_loads']-e['cache_evictions']==len(e['load_lifecycle']['residents'])==8
    assert s['candidates_examined']==s['skipped_resident']+s['skipped_no_victim']+s['skipped_lower_value']+s['speculative_loads']
    assert s['planning_admission_ns']==s['planning_control_ns']+s['speculative_admission_ns']+s['planning_release_wait_ns']
    assert d['prediction']['stats']['predictions']>0 and d['prediction']['stats']['matching_verifications']>0
    assert s['speculative_loads']>0 if k else s['speculative_loads']==0
    assert row['timing']['output_tokens']==len(row['token_ids']) and len(row['timing']['delivery_events'])>1


def run(plans,output):
    # Validate every versioned manifest/hash before loading the model.
    expected={'smoke.v1.json'}|{f'k{k}.v1.json' for k in BUDGETS}
    index=json.loads((plans/'index.json').read_text())
    if set(index)!=expected:raise ValueError('Unexpected plan set')
    for name,digest in index.items():
        path=plans/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('Plan hash changed')
        manifest=load_plan(path)
        label=name.split('.')[0]
        expected_k=2 if label=='smoke' else int(label[1:])
        if manifest['top_k']!=expected_k or manifest['protocol']!=('budget-smoke-v1' if label=='smoke' else 'budget-sweep-v1'):
            raise ValueError('Unexpected budget/protocol association')
    output.mkdir(parents=True,exist_ok=False)
    (output/'plan_index.json').write_text(json.dumps(index,indent=2)+'\n')
    os.environ['VLLM_RESIDENCY_PREFETCH_BUDGET']='2'
    llm=evaluate(plans/'smoke.v1.json',output/'smoke')
    smoke=records(output/'smoke');assert len(smoke)==1
    validate(smoke[0],2)
    (output/'smoke_passed.json').write_text(json.dumps(dict(budget=2,validated=True))+'\n')
    reference=None; pool=None
    for k in BUDGETS:
        os.environ['VLLM_RESIDENCY_PREFETCH_BUDGET']=str(k)
        setup=llm.llm_engine.collective_rpc('set_prefetch_budget',args=(k,))[0]
        assert setup['budget']==k and setup['environment']==str(k) and setup['cache_bytes']==75497472
        if pool is None:pool=setup['pointers']
        assert setup['pointers']==pool
        destination=output/f'k{k}'
        evaluate(plans/f'k{k}.v1.json',destination,llm=llm)
        (destination/'budget_setup.json').write_text(json.dumps(setup,indent=2)+'\n')
        rows=records(destination);assert len(rows)==2
        for row in rows:
            validate(row,k)
            assert row['token_ids'][:len(smoke[0]['token_ids'])]==smoke[0]['token_ids']
            work=tuple(row['diagnostics']['speculation'][key] for key in
                       ('proposals','proposed_tokens','verifications','verified_tokens','accepted_tokens'))
            comparison=(row['token_ids'],work)
            if reference is None:reference=comparison
            assert comparison==reference,'Cross-budget output/work mismatch'
        print(json.dumps(dict(budget=k,validated=True,measured_requests=2)),flush=True)
    (output/'summary.json').write_text(json.dumps(dict(validated=True,smoke_requests=2,
        sweep_requests=20,measured_sweep_requests=10,budgets=list(BUDGETS)),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare',action='store_true');group.add_argument('--run-gpu',action='store_true')
    parser.add_argument('--plan-dir',type=Path);parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    if args.prepare:prepare_plans(args.output_dir)
    elif args.plan_dir is None:parser.error('--plan-dir required for GPU execution')
    else:run(args.plan_dir,args.output_dir)
