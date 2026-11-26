"""Approved single-prompt capacity protocol; one fresh worker per capacity."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from .capacity import checkpoint_slot_bytes
from .performance_eval import prepare,load_plan,evaluate
from .measurement import audit_accounting

SLOTS=(8,16,32,64)


def prepare_plans(output):
    output.mkdir(parents=True,exist_ok=False)
    size=checkpoint_slot_bytes('models/qwen3-target')
    with tempfile.TemporaryDirectory() as tmp:
        prepare(Path(tmp)/'base',pilot=True)
        base=load_plan(Path(tmp)/'base'/'manifest.json')
    index={}
    for label,n in [('smoke16',16)]+[(f'slots{n}',n) for n in SLOTS]:
        m=dict(base,protocol='capacity-smoke-v1' if label=='smoke16' else 'capacity-sweep-v1',
               modes=['demand','guided'],cache_slots=n,expert_slot_bytes=size,cache_bytes=n*size)
        if label=='smoke16':m.update(cache_states=['cold'],max_tokens=12)
        path=output/(label+'.v1.json');path.write_text(json.dumps(m,indent=2)+'\n')
        load_plan(path);index[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    (output/'index.json').write_text(json.dumps(index,indent=2)+'\n')


def records(path):
    return [json.loads(line) for line in (path/'requests.jsonl').read_text().splitlines()]


def validate(row,n):
    d=row['diagnostics'];e=d['execution'];s=e['scheduler'];c=e['load_lifecycle']['counts']
    audit_accounting(e,e['expert_slot_bytes'])
    assert e['configured_capacity']==e['cache_capacity']==n
    assert e['cache_allocated_bytes']==d['cache_bytes']==n*e['expert_slot_bytes']
    assert e['occupied_slots']==len(e['load_lifecycle']['residents'])<=e['peak_occupancy']<=n
    assert c['carried_loads']+e['cache_loads']-e['cache_evictions']==e['occupied_slots']
    assert c['evictions']==e['cache_evictions'] and c.get('aborted_passes',0)==0
    assert d['expert_gpu_bytes']==0 and d['layers']==list(range(48))
    assert e['prefetch_budget']==8 and e['active_prefetch_budget']==(8 if row['mode']=='guided' else 0)
    assert s['planning_admission_ns']==s['planning_control_ns']+s['speculative_admission_ns']+s['planning_release_wait_ns']
    assert s['candidates_examined']==s['skipped_resident']+s['skipped_no_victim']+s['skipped_lower_value']+s['speculative_loads']
    assert c.get('speculative_loads',0)==sum(c.get(key,0) for key in
        ('speculative_evicted_used','speculative_evicted_never_used','speculative_resident_used','speculative_resident_never_used'))
    if row['mode']=='guided':
        assert d['prediction']['stats']['matching_verifications']>0 and s['speculative_loads']>0
    else:assert s['speculative_loads']==0
    assert row['timing']['output_tokens']==len(row['token_ids']) and len(row['timing']['delivery_events'])>1


def work(row):
    return tuple(row['diagnostics']['speculation'][key] for key in
        ('proposals','proposed_tokens','verifications','verified_tokens','accepted_tokens'))


def child(plans,output,n,smoke):
    output.mkdir(parents=True,exist_ok=False)
    # Before worker initialization and any GPU cache allocation.
    os.environ['VLLM_CPU_EXPERT_CACHE_SLOTS']=str(n)
    os.environ['VLLM_RESIDENCY_PREFETCH_BUDGET']='8'
    os.environ['VLLM_CPU_EXPERT_CACHE_BYTES']=str(load_plan(plans/f'slots{n}.v1.json')['cache_bytes'])
    memory=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.free,memory.total',
                                     '--format=csv,noheader,nounits'],text=True)
    (output/'gpu_feasibility.txt').write_text(memory)
    rows=memory.strip().splitlines()
    if len(rows)!=1 or float(rows[0].split(',')[1])<30*1024:
        raise RuntimeError('Require one GPU with at least 30 GiB free before model initialization')
    llm=None;pool=None
    if smoke:
        llm=evaluate(plans/'smoke16.v1.json',output/'smoke')
        rs=records(output/'smoke');assert len(rs)==2
        for row in rs:validate(row,n)
        assert rs[0]['token_ids']==rs[1]['token_ids'] and work(rs[0])==work(rs[1])
        pool=rs[0]['diagnostics']['execution']['cache_pointers']
        assert rs[1]['diagnostics']['execution']['cache_pointers']==pool
        (output/'smoke_passed.json').write_text(json.dumps(dict(slots=n,passed=True))+'\n')
        print('16-slot smoke passed',flush=True)
    evaluate(plans/f'slots{n}.v1.json',output/'sweep',llm=llm)
    rs=records(output/'sweep');assert len(rs)==4
    for row in rs:
        validate(row,n)
        pointers=row['diagnostics']['execution']['cache_pointers']
        if pool is None:pool=pointers
        assert pool==pointers
        assert row['token_ids']==rs[0]['token_ids'] and work(row)==work(rs[0])
    (output/'validated.json').write_text(json.dumps(dict(slots=n,passed=True,measured_requests=4))+'\n')
    print(json.dumps(dict(slots=n,validated=True)),flush=True)


def run(plans,output):
    index=json.loads((plans/'index.json').read_text())
    if set(index)!={'smoke16.v1.json'}|{f'slots{n}.v1.json' for n in SLOTS}:
        raise ValueError('Unexpected plan set')
    size=checkpoint_slot_bytes('models/qwen3-target')
    for name,digest in index.items():
        path=plans/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('Plan hash changed')
        m=load_plan(path);n=16 if name.startswith('smoke') else int(name.split('.')[0][5:])
        if m['cache_slots']!=n or m['expert_slot_bytes']!=size:raise ValueError('Checkpoint/capacity mismatch')
        if m['protocol']!=('capacity-smoke-v1' if name.startswith('smoke') else 'capacity-sweep-v1'):
            raise ValueError('Protocol mismatch')
    output.mkdir(parents=True,exist_ok=False)
    (output/'plan_index.json').write_text(json.dumps(index,indent=2)+'\n')
    reference=None
    # Smoke must precede all sweep configurations. Reuse its 16-slot worker;
    # other capacities start fresh workers, with no resizing of a live cache.
    for n in (16,8,32,64):
        cmd=[sys.executable,'-m','residency.capacity_sweep','--child','--slots',str(n),
             '--plan-dir',str(plans),'--output-dir',str(output/f'slots{n}')]
        if n==16:cmd.append('--smoke')
        with (output/f'slots{n}.log').open('x') as log:
            subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        for row in records(output/f'slots{n}'/'sweep'):
            comparison=(row['token_ids'],work(row))
            if reference is None:reference=comparison
            assert comparison==reference,'Cross-capacity output/acceptance mismatch'
        print(json.dumps(dict(slots=n,validated=True)),flush=True)
    (output/'summary.json').write_text(json.dumps(dict(passed=True,capacities=list(SLOTS),
        modes=['demand','guided'],smoke_requests=4,sweep_requests=32,measured_sweep_requests=16),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--prepare',action='store_true');g.add_argument('--run-gpu',action='store_true');g.add_argument('--child',action='store_true')
    p.add_argument('--plan-dir',type=Path);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--slots',type=int,choices=SLOTS);p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.prepare:prepare_plans(a.output_dir)
    elif a.plan_dir is None:p.error('--plan-dir is required')
    elif a.child:
        if a.slots is None:p.error('--slots required for child')
        child(a.plan_dir,a.output_dir,a.slots,a.smoke)
    else:run(a.plan_dir,a.output_dir)
