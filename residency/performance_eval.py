"""Prepare a frozen validation plan; GPU evaluation requires --run-gpu and approval."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from .measurement import RequestClock,audit_accounting
from .guided_comparison import ComparisonWorker

PROMPT_IDS=('alpaca_002962','mbpp_000025','gsm8k_000563')


def prepare(output,pilot=False):
    output.mkdir(parents=True,exist_ok=False)
    workload=Path('prompts/workload_v2.jsonl')
    rows=[json.loads(line) for line in workload.read_text().splitlines()]
    selected=[next(row for row in rows if row['id']==pid) for pid in (PROMPT_IDS[:1] if pilot else PROMPT_IDS)]
    assert all(row['split']=='validation' for row in selected)
    manifest=dict(schema=1,protocol='pilot' if pilot else 'baseline',workload_sha256=hashlib.sha256(workload.read_bytes()).hexdigest(),
        prompts=[{k:row[k] for k in ('id','prompt','split','category','topic_family')} for row in selected],
        seeds=[2430],repeats=1 if pilot else 2,cache_states=['cold','warm'],modes=['demand','observation','guided'],
        max_tokens=24,warmup_tokens=12,max_model_len=256,max_num_batched_tokens=128,
        cache_bytes=75497472,top_k=8,lookahead=4,threads=4)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('CPU-only plan prepared:',6*len(selected)*manifest['repeats'],'measured requests;',
          3*len(selected)*manifest['repeats'],'warm primers;',3*len(selected)*manifest['repeats'],'mode/prompt warmups.')


def load_plan(path):
    manifest=json.loads(path.read_text())
    workload=Path('prompts/workload_v2.jsonl')
    if hashlib.sha256(workload.read_bytes()).hexdigest()!=manifest['workload_sha256']:
        raise ValueError('Frozen workload changed')
    protocol=manifest.get('protocol')
    capacity_protocol=protocol in ('capacity-smoke-v1','capacity-sweep-v1')
    if protocol not in ('pilot','baseline','budget-smoke-v1','budget-sweep-v1','capacity-smoke-v1','capacity-sweep-v1'):raise ValueError('Unknown protocol')
    budget_protocol=protocol in ('budget-smoke-v1','budget-sweep-v1')
    smoke=protocol=='budget-smoke-v1'
    pilot=protocol=='pilot' or budget_protocol or capacity_protocol
    expected_ids=list(PROMPT_IDS[:1] if pilot else PROMPT_IDS)
    if [p['id'] for p in manifest['prompts']]!=expected_ids:
        raise ValueError('Unexpected prompt selection')
    rows={r['id']:r for r in map(json.loads,workload.read_text().splitlines())}
    for prompt in manifest['prompts']:
        if prompt['split']!='validation' or any(prompt[k]!=rows[prompt['id']][k] for k in prompt):
            raise ValueError('Prompt/split/provenance mismatch')
    fixed=dict(schema=1,seeds=[2430],repeats=1 if pilot else 2,cache_states=['cold','warm'],
               modes=['demand','observation','guided'],max_tokens=24,warmup_tokens=12,
               max_model_len=256,max_num_batched_tokens=128,cache_bytes=75497472,
               top_k=8,lookahead=4,threads=4)
    if budget_protocol:
        if type(manifest.get('top_k')) is not int or manifest['top_k'] not in (0,2,4,6,8):
            raise ValueError('Unsupported speculative budget')
        fixed.update(modes=['guided'],top_k=manifest['top_k'])
        if smoke:
            fixed.update(top_k=2,cache_states=['cold'],max_tokens=12)
    if capacity_protocol:
        slots=manifest.get('cache_slots')
        size=manifest.get('expert_slot_bytes')
        if type(slots) is not int or slots not in (8,16,32,64) or type(size) is not int or size<=0:
            raise ValueError('Invalid capacity manifest')
        fixed.update(modes=['demand','guided'],cache_bytes=slots*size)
        if protocol=='capacity-smoke-v1':
            fixed.update(cache_slots=16,cache_states=['cold'],max_tokens=12)
    if any(manifest.get(k)!=v for k,v in fixed.items()):
        raise ValueError('Fixed evaluation configuration changed')
    return manifest


class MeasurementWorker(ComparisonWorker):
    def set_prefetch_budget(self, budget):
        # Explicit sweep-only reconfiguration at an inactive request boundary.
        if type(budget) is not int or budget not in (0,2,4,6,8):
            raise ValueError('Unsupported speculative budget')
        e=self.model_runner.get_model()._residency_execution
        if e.scheduler.active:raise RuntimeError('Cannot change budget during a pass')
        os.environ['VLLM_RESIDENCY_PREFETCH_BUDGET']=str(budget)
        e.prefetch_budget=budget
        e.configure_guidance(e.guided)
        return dict(budget=budget,environment=os.environ['VLLM_RESIDENCY_PREFETCH_BUDGET'],
                    cache_bytes=e.store.allocated_bytes,
                    pointers=[b.data_ptr() for b in e.store.buffers])

    def get_measurement_diagnostics(self):
        model=self.model_runner.get_model();e=model._residency_execution
        experts=[p for name,p in model.named_parameters() if 'w13_weight' in name or 'w2_weight' in name]
        assert len(experts)==96 and all(p.device.type=='cpu' and p.is_pinned() for p in experts)
        owned=sum(b.numel()*b.element_size() for b in e.store.buffers)
        assert owned==e.store.allocated_bytes==e.store.capacity*e.store.slot_bytes
        assert len(e.cache.resident)<=e.cache.peak_occupancy<=e.store.capacity and not e.scheduler.active
        result=dict(execution=e.diagnostics(),speculation=dict(self.model_runner._residency_spec_stats),
                    cache_bytes=e.store.allocated_bytes,expert_gpu_bytes=0,layers=sorted(e.executed_layers))
        import torch
        free,total=torch.cuda.mem_get_info()
        result['gpu_memory']=dict(free_bytes=free,total_bytes=total,
            allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved())
        tracker=self.model_runner._residency_proposals
        if hasattr(tracker,'observer'):result['prediction']=tracker.observer.diagnostics()
        return result


def request(llm,prompt,params):
    # Offline LLM.enqueue forces FINAL_ONLY. The V1 engine's declared raw-prompt
    # API retains CUMULATIVE output; rendering/tokenization stay inside E2E.
    from uuid import uuid4
    timer=RequestClock()
    external_request_id=uuid4().hex
    # add_request returns an internal ID with a randomized suffix. Streamed
    # RequestOutput objects carry the supplied external ID instead.
    llm.llm_engine.add_request(external_request_id,prompt,params)
    final=None
    while llm.llm_engine.has_unfinished_requests():
        for response in llm.llm_engine.step():
            if response.request_id == external_request_id and response.outputs:
                timer.observe(len(response.outputs[0].token_ids))
                if response.finished:final=response
    timing=timer.finish()
    if final is None:raise RuntimeError('No final output')
    return final,timing


def evaluate(manifest_path,output,llm=None):
    # This function is never called in Phase A. All engine behavior remains
    # unvalidated until the separately approved GPU pilot.
    output.mkdir(parents=True,exist_ok=False)
    manifest=load_plan(manifest_path)
    if manifest['protocol'].startswith('capacity-'):
        from .capacity import checkpoint_slot_bytes
        if manifest['expert_slot_bytes']!=checkpoint_slot_bytes('models/qwen3-target'):
            raise ValueError('Manifest expert size differs from checkpoint metadata')
    # This frozen Phase B protocol records K=8. A future budget study needs
    # its own explicit protocol rather than silently changing this manifest.
    if os.getenv('VLLM_RESIDENCY_PREFETCH_BUDGET', '8') != str(manifest['top_k']):
        raise ValueError('Prefetch budget differs from frozen evaluation manifest')
    if os.getenv('VLLM_CPU_EXPERT_CACHE_SLOTS','8')!=str(manifest.get('cache_slots',8)):
        raise ValueError('Cache slots differ from evaluation manifest')
    for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        if os.getenv(name)!='4':raise ValueError('Set all documented CPU thread limits to 4')
    os.environ.update(VLLM_CPU_BACKED_EXPERTS='1',VLLM_CPU_EXPERT_CACHE_BYTES=str(manifest['cache_bytes']),
                      VLLM_RESIDENCY_PROPOSAL_IDENTITY='1',VLLM_RESIDENCY_OBSERVE='0',VLLM_RESIDENCY_GUIDED='0')
    import platform,subprocess
    provenance=dict(manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        vllm_commit=subprocess.check_output(['git','-C','runtime/vllm','rev-parse','HEAD'],text=True).strip(),
        python=platform.python_version(),threads={key:os.environ[key] for key in
        ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS')},
        precision='bfloat16',eager=True,async_scheduling=False,prefix_caching=False,
        speculative_tokens=2,adaptive=False,temperature=0,seed=2430,gpu_memory_utilization=.5,
        model_metadata_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
            [Path('models/qwen3-target/config.json'),Path('models/qwen3-target/model.safetensors.index.json'),
             Path('models/eagle3-draft/config.json')]})
    provenance.update(prefetch_budget=manifest['top_k'],reused_engine=llm is not None,
                      cache_slots=manifest.get('cache_slots',8),cache_bytes=manifest['cache_bytes'])
    provenance['project_dirty']=subprocess.check_output(['git','status','--porcelain'],text=True)
    provenance['vllm_dirty']=subprocess.check_output(['git','-C','runtime/vllm','status','--porcelain'],text=True)
    if provenance['project_dirty'] or provenance['vllm_dirty']:
        raise ValueError('Commit/review working-tree changes before GPU evaluation')
    (output/'run_info.json').write_text(json.dumps(provenance,indent=2)+'\n')
    from vllm import LLM,SamplingParams
    from vllm.sampling_params import RequestOutputKind
    if llm is None:
        llm=LLM(model='models/qwen3-target',dtype='bfloat16',enforce_eager=True,max_num_seqs=1,
        max_model_len=256,max_num_batched_tokens=128,gpu_memory_utilization=.5,
        async_scheduling=False,enable_prefix_caching=False,kernel_config={'moe_backend':'triton'},seed=2430,
        speculative_config=dict(method='eagle3',model='models/eagle3-draft',num_speculative_tokens=2,
                                enable_adaptive_verification=False),
        worker_extension_cls='residency.performance_eval.MeasurementWorker')
    (output/'manifest.json').write_bytes(manifest_path.read_bytes())
    records=[]
    for repeat in range(manifest['repeats']):
        modes=manifest['modes'] if repeat%2==0 else list(reversed(manifest['modes']))
        for mode in modes:
            llm.llm_engine.collective_rpc('set_residency_comparison_mode',args=(mode,))
            for warmup in manifest['prompts']:
                request(llm,warmup['prompt'],SamplingParams(temperature=0,max_tokens=manifest['warmup_tokens'],seed=2430,output_kind=RequestOutputKind.CUMULATIVE))
            for prompt in manifest['prompts']:
                for state in manifest['cache_states']:
                    llm.llm_engine.collective_rpc('set_residency_comparison_mode',args=(mode,))
                    params=SamplingParams(temperature=0,max_tokens=manifest['max_tokens'],seed=2430,output_kind=RequestOutputKind.CUMULATIVE)
                    if state=='warm':
                        request(llm,prompt['prompt'],params)
                        llm.llm_engine.collective_rpc('set_residency_comparison_mode',args=(mode,True))
                    response,timing=request(llm,prompt['prompt'],params)
                    # Named RPC is outside the request latency clock; no CUDA
                    # timing fences are inserted inside decode iterations.
                    diagnostics=llm.llm_engine.collective_rpc('get_measurement_diagnostics')[0]
                    if diagnostics['execution']['prefetch_budget']!=manifest['top_k']:
                        raise RuntimeError('Worker budget/manifest mismatch')
                    if (diagnostics['cache_bytes']!=manifest['cache_bytes'] or
                            diagnostics['execution']['cache_capacity']!=manifest.get('cache_slots',8)):
                        raise RuntimeError('Worker capacity/manifest mismatch')
                    audit_accounting(diagnostics['execution'],diagnostics['execution']['expert_slot_bytes'])
                    spec=diagnostics['speculation']
                    acceptance=spec['accepted_tokens']/spec['verified_tokens'] if spec['verified_tokens'] else None
                    record=dict(prompt_id=prompt['id'],request_id=response.request_id,mode=mode,cache_state=state,repeat=repeat,seed=2430,
                        timing=timing,diagnostics=diagnostics,acceptance_rate=acceptance,
                        token_ids=response.outputs[0].token_ids,text=response.outputs[0].text)
                    records.append(record)
                    with (output/'requests.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
    mismatches=[]
    for prompt in manifest['prompts']:
        for state in manifest['cache_states']:
            for repeat in range(manifest['repeats']):
                rows=[r for r in records if r['prompt_id']==prompt['id'] and r['cache_state']==state and r['repeat']==repeat]
                if any(r['token_ids']!=rows[0]['token_ids'] for r in rows):mismatches.append([prompt['id'],state,repeat])
    cross_cache=[]
    work=[]
    for prompt in manifest['prompts']:
        for repeat in range(manifest['repeats']):
            rows=[r for r in records if r['prompt_id']==prompt['id'] and r['repeat']==repeat]
            if any(r['token_ids']!=rows[0]['token_ids'] for r in rows):cross_cache.append([prompt['id'],repeat])
            fields=('proposals','proposed_tokens','verifications','verified_tokens','accepted_tokens')
            counts=lambda r:tuple(r['diagnostics']['speculation'][k] for k in fields)
            if any(counts(r)!=counts(rows[0]) for r in rows):work.append([prompt['id'],repeat])
    (output/'summary.json').write_text(json.dumps(dict(requests=len(records),token_mismatches=mismatches,
        cross_cache_token_mismatches=cross_cache,work_mismatches=work),indent=2)+'\n')
    if mismatches or cross_cache or work:raise RuntimeError('Output/work mismatch; inspect per-request records')
    return llm


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare',action='store_true');group.add_argument('--run-gpu',action='store_true')
    p.add_argument('--pilot',action='store_true',help='Prepare one-prompt API pilot only')
    p.add_argument('--manifest',type=Path);p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    if args.pilot and not args.prepare:p.error('--pilot is only for plan preparation')
    if args.prepare:prepare(args.output_dir,args.pilot)
    elif args.manifest is None:p.error('--run-gpu requires --manifest')
    else:evaluate(args.manifest,args.output_dir)
