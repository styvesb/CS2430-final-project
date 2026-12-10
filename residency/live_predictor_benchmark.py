"""Paired live expert predictor study, using the existing VPR system harness.

No training. Primary and secondary phases persist independently. One target load
per global expert-cache capacity. Diagnostics are excluded from headline timing.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback

import numpy as np

from .async_benchmark import BenchmarkWorker,work
from .measurement import audit_accounting
from .system_benchmark import PROMPTS,sha,write

ROOT=Path(__file__).resolve().parents[1]
STUDY=ROOT/'experiments/alternative_predictors_20261128_v1'
PRIMARY=('demand','ridge','mlp','union_residual')
SECONDARY=('p1','p2','p2_p6')
MODES=PRIMARY+SECONDARY


def prepare(root, *, sweep=False):
    root.mkdir(parents=True,exist_ok=False)
    artifacts={}
    definitions={
        'ridge':(ROOT/'experiments/vpr_prediction_scaling_20261106_v2/1463/ridge_best.npz','ridge',2),
        'mlp':(ROOT/'experiments/vpr_prediction_scaling_20261106_v2/1463/mlp_best.npz','mlp',2),
        'union_residual':(STUDY/'union_residual_rankloss/best.pt','union_residual',2),
        'p1':(STUDY/'p1_r96_bce/best.pt','p1',1),
        'p2':(STUDY/'p2_bce/best.pt','p2',1),
        'p6':(STUDY/'p6_rankloss/best.pt','p6',2)}
    copies=root/'checkpoints';copies.mkdir()
    for name,(path,kind,positions) in definitions.items():
        copy=copies/(name+path.suffix);shutil.copy2(path,copy)
        artifacts[name]=dict(path=str(copy.resolve()),source=str(path),sha256=sha(copy),kind=kind,positions=positions)
    manifest=dict(protocol='live-alternatives-v1',seed=2430,slots=[64,8],slot_scope='global across all 48 layers',
        expert_slot_bytes=9437184,prompts=[dict(id=f'system_20261106_{i:02d}',category=k,prompt=p) for i,(k,p) in enumerate(PROMPTS)],
        repeats=3,max_tokens=24,temperature=0,ignore_eos=True,warmups_per_mode=1,
        cache_state='cold before each request, including diagnostics and warmups',
        primary=PRIMARY,secondary=SECONDARY,lru_alias='demand: existing no-score victim policy is LRU',
        speculative_tokens=2,adaptive=False,async_scheduling=False,transfer_mode='async',
        top_k=8,lookahead=4,predictor_dtype='bfloat16; float32 normalization; float16 trace rounding',
        predictor_execution='CUDA Graph replay, raw GPU taps, CPU score readback for existing scheduler',
        primary_issue='both draft states at identity publication, matching the existing harness',
        early_issue='state 1 immediately after draft forward 1; accumulated union after forward 2',
        refinement='P6 candidate-one probability combined with P2 candidate-two probability by product of complements',
        p1_selection='p1_r96_bce, as explicitly requested; report also retains near-tied rankloss model',
        ordering='cyclic prompt/repetition rotation within phase; reverse on odd repetition',
        diagnostic_instrumentation='native route blocks, sampled/accepted decisions, async CUDA timing events; separate runs',
        headline_instrumentation='existing host counters only; no route hashes or CUDA timing events',
        artifacts=artifacts)
    if sweep:
        manifest.update(protocol='live-union-capacity-v1', primary=['demand','union_residual'],
            secondary=[], slots=[2048,128,256,512,1024,8,64],
            kv_cache_memory_bytes=194496*49*2048, expected_kv_blocks=194496//16,
            kv_basis='64-slot anchor KV token count, fixed across capacities; both anchors remeasured')
    write(root/'manifest.json',manifest)
    (root/'manifest.sha256').write_text(sha(root/'manifest.json')+'\n')
    paths=list(Path('residency').glob('*.py'))+list(Path('prediction').glob('*.py'))
    paths+= [Path('runtime/vllm/vllm/v1/worker/gpu/model_runner.py'),
             Path('runtime/vllm/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py')]
    write(root/'source_hashes.json',{str(p):sha(p) for p in paths})
    for p in paths:
        destination=root/'source_snapshot'/p;destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,destination)
    (root/'runtime.patch').write_text(subprocess.check_output(['git','-C','runtime/vllm','diff'],text=True))
    write(root/'provenance.json',dict(project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        vllm_base=subprocess.check_output(['git','-C','runtime/vllm','rev-parse','HEAD'],text=True).strip(),
        git_status=subprocess.check_output(['git','status','--short'],text=True),
        models={str(p):sha(p) for p in [Path('models/qwen3-target/config.json'),
          Path('models/qwen3-target/model.safetensors.index.json'),Path('models/eagle3-draft/config.json')]},
        gpu=subprocess.check_output(['nvidia-smi'],text=True)))
    print('Prepared',root,flush=True)


class LiveWorker(BenchmarkWorker):
    def sweep_memory(self):
        import torch
        runner = self.model_runner
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        return dict(kv_blocks=runner.kv_cache_config.num_blocks,
                    kv_bytes=sum(t.size for t in runner.kv_cache_config.kv_cache_tensors),
                    allocated_bytes=torch.cuda.memory_allocated(),
                    reserved_bytes=torch.cuda.memory_reserved(),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    device_used_bytes=total-free, device_total_bytes=total)

    def set_live_mode(self,policy,artifacts,diagnostic=False):
        from .live_predictors import GraphReadout,LiveObserver,CorrectnessAudit,copy_ready
        from .async_metrics import AsyncMetrics
        runner=self.model_runner;e=runner.get_model()._residency_execution
        if e.scheduler.active:raise RuntimeError('Mode change during active pass')
        e.scheduler.route_audit=None;runner._live_audit=None
        # Stop metric event recording before draining/resetting the old request.
        e.cache.transfer_backend.metrics=None
        self.set_residency_comparison_mode('demand',False)
        if not hasattr(self,'_gpu_readouts'):
            self._gpu_readouts={};self._gpu_readout_errors={}
            for key,a in artifacts.items():
                try:self._gpu_readouts[key]=GraphReadout(a,a['positions'])
                except Exception:self._gpu_readout_errors[key]=traceback.format_exc()
            self._live_observers={key:LiveObserver(key,self._gpu_readouts,e) for key in MODES}
            self._original_loaded=e.cache.tracker.loaded
            self._original_demand=e.cache.tracker.demand
        required=() if policy=='demand' else (('p2','p6') if policy=='p2_p6' else (policy,))
        for key in required:
            if key not in self._gpu_readouts:
                raise RuntimeError('Unavailable predictor '+key+': '+self._gpu_readout_errors[key])
        observer=self._live_observers[policy];observer.reset()
        tracker=runner._proposal_tracker();tracker.observer=observer
        observer.enabled=observer.guided=(policy!='demand')
        os.environ['VLLM_RESIDENCY_GUIDED']='1' if observer.guided else '0'
        e.configure_guidance(observer.guided);e.scheduler.score_tie_rule='expert_id'
        e.scheduler.eviction_policy='default'
        runner.speculator._live_predictor=observer
        cache=e.cache;backend=cache.transfer_backend
        cache.tracker.loaded=self._original_loaded;cache.tracker.demand=self._original_demand
        audit=None
        if diagnostic:
            audit=CorrectnessAudit();e.scheduler.route_audit=audit;runner._live_audit=audit
            audit.readiness_instrumentation='state_or_event_v2'
            backend.metrics=AsyncMetrics(backend)
            def loaded(key,load_id,origin):
                self._original_loaded(key,load_id,origin)
                stage=observer.stage
                if stage is None and origin=='speculative' and key in getattr(observer,'extra_requested',set()):
                    stage='p6_selected'
                audit.loads.append(dict(key=key,load_id=load_id,origin=origin,
                    stage=stage,refinement=len(audit.refinements)-1 if stage in ('p6','p6_selected') else None))
            def demand(key):
                load_id=cache.tracker.active[key]['load_id']
                if load_id not in audit.first_use:
                    handle=backend.lifecycle.resident[key]
                    audit.first_use[load_id]=dict(load_id=load_id,key=key,
                        ready_at_host_demand=bool(copy_ready(backend.lifecycle._slot(handle))))
                return self._original_demand(key)
            cache.tracker.loaded=loaded;cache.tracker.demand=demand
        self._current_audit=audit
        # Graph setup and all head allocations happen outside request timing.
        import torch
        torch.cuda.synchronize()
        return dict(policy=policy,diagnostic=diagnostic,resident_keys=sorted(cache.resident),
            bytes=e.store.allocated_bytes,capacity=cache.capacity,pointers=[b.data_ptr() for b in e.store.buffers],
            memory_allocated=torch.cuda.memory_allocated(),all_readouts_resident=not self._gpu_readout_errors,
            readout_errors=self._gpu_readout_errors)

    def live_diagnostics(self):
        e=self.model_runner.get_model()._residency_execution
        e.cache.drain_transfers()
        result=self.get_measurement_diagnostics()
        result['matching_proposals']=sum(x.get('matched',False) for x in self.model_runner._residency_proposals.events)
        result['audit']=self._current_audit.snapshot() if self._current_audit else None
        life=result['execution']['load_lifecycle']
        life.pop('recent_events',None);life.pop('residents',None)
        return result


def validate(row,reference=None):
    from .live_predictors import valid_decisions
    d=row['diagnostics'];e=d['execution']
    audit_accounting(e,9437184)
    assert e['cache_capacity']==row['slots'] and e['cache_allocated_bytes']==row['slots']*9437184
    assert e['peak_occupancy']<=row['slots'] and d['expert_gpu_bytes']==0
    assert d['layers']==list(range(48))
    assert len(row['token_ids'])==row['timing']['output_tokens']==24
    assert row['timing']['delivery_events'][0]['cumulative_tokens']==1
    assert not e['async_lifecycle']['pending'] and not e['async_lifecycle']['readers']
    assert e['lifecycle']['resets']==0
    if reference:
        assert row['token_ids']==reference['token_ids'],'Generated tokens differ'
        keys=('proposals','proposed_tokens','verifications','verified_tokens','accepted_tokens')
        assert tuple(d['speculation'][k] for k in keys)==tuple(reference['diagnostics']['speculation'][k] for k in keys),'Acceptance/work differs'
        if d['audit'] is not None:
            ref=reference['diagnostics']['audit']
            assert ref is not None
            assert d['audit']['native_routes_sha256']==ref['native_routes_sha256'],'Native expert IDs differ'
            assert valid_decisions(d['audit']['accepted'])==valid_decisions(ref['accepted']),'Accepted/sampled token sequences differ'
    if row['policy']=='demand':assert e['scheduler']['speculative_loads']==0
    else:
        p=d['prediction'];s=p['stats']
        assert s['matching_verifications']==d['matching_proposals']==e['lifecycle']['guided_passes']>0
        assert not p['pending'] and not p['rejected']
        assert e['scheduler']['speculative_loads']>0
        if row['policy'] in SECONDARY:assert s['early_predictions']>0
        if row['policy']=='p2_p6':assert s['p6_extra_loads']>=0
    if row['kind']=='measured':assert e['async_metrics'] is None and d['audit'] is None


def run(root,slots):
    manifest=json.loads((root/'manifest.json').read_text())
    assert sha(root/'manifest.json')==(root/'manifest.sha256').read_text().strip()
    for p,digest in json.loads((root/'source_hashes.json').read_text()).items():
        assert sha(p)==digest,f'Source changed: {p}'
    out=root/f'slots{slots}';out.mkdir(exist_ok=False)
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[key]='4'
    os.environ.update(VPR_TRACE_EXECUTION='0',VLLM_CPU_BACKED_EXPERTS='1',
        VLLM_CPU_EXPERT_CACHE_SLOTS=str(slots),VLLM_CPU_EXPERT_CACHE_BYTES=str(slots*9437184),
        VLLM_RESIDENCY_TRANSFER_MODE='async',VLLM_RESIDENCY_ASYNC_METRICS='0',
        VLLM_RESIDENCY_PREFETCH_BUDGET='8',VLLM_RESIDENCY_PROPOSAL_IDENTITY='1',
        VLLM_RESIDENCY_GUIDED='0',VLLM_RESIDENCY_OBSERVE='0',VLLM_RESIDENCY_EVICTION_POLICY='default')
    for key in ('VLLM_RESIDENCY_ORACLE_RECORD','VLLM_RESIDENCY_ORACLE_REPLAY','CS2430_TRACE_DIR'):os.environ.pop(key,None)
    sweep=manifest['protocol']=='live-union-capacity-v1'
    # The backend also accepts exact byte budgets without the legacy slot allowlist.
    if sweep:
        os.environ.pop('VLLM_CPU_EXPERT_CACHE_SLOTS',None)
    from vllm import LLM,SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from .performance_eval import request
    llm=None;started=time.time()
    try:
        llm=LLM(model='models/qwen3-target',dtype='bfloat16',enforce_eager=True,max_num_seqs=1,
            max_model_len=512,max_num_batched_tokens=512,gpu_memory_utilization=.5,
            async_scheduling=False,enable_prefix_caching=False,kernel_config={'moe_backend':'triton'},seed=2430,
            speculative_config=dict(method='eagle3',model='models/eagle3-draft',num_speculative_tokens=2,
                                    enable_adaptive_verification=False),
            worker_extension_cls='residency.live_predictor_benchmark.LiveWorker',
            **({'kv_cache_memory_bytes':manifest['kv_cache_memory_bytes']} if sweep else {}))
        write(out/'startup.json',dict(seconds=time.time()-started))
        params=SamplingParams(temperature=0,max_tokens=24,ignore_eos=True,seed=2430,output_kind=RequestOutputKind.CUMULATIVE)
        def execute(policy,prompt,kind,repeat,reference=None):
            diagnostic=kind=='correctness'
            setup=llm.llm_engine.collective_rpc('set_live_mode',args=(policy,manifest['artifacts'],diagnostic))[0]
            assert not setup['resident_keys'] and setup['bytes']==slots*9437184
            if sweep and not (out/'memory_start.json').exists():
                memory=llm.llm_engine.collective_rpc('sweep_memory')[0]
                write(out/'memory_start.json',memory)
                assert memory['kv_blocks']==manifest['expected_kv_blocks'], memory
                assert setup['all_readouts_resident'],setup['readout_errors']
            start=time.time();response,timing=request(llm,prompt['prompt'],params)
            row=dict(policy=policy,slots=slots,prompt_id=prompt['id'],kind=kind,repeat=repeat,
                start_unix=start,end_unix=time.time(),token_ids=response.outputs[0].token_ids,
                text=response.outputs[0].text,timing=timing,setup=setup)
            with (out/'generations.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            row['diagnostics']=llm.llm_engine.collective_rpc('live_diagnostics')[0]
            with (out/'requests.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            validate(row,reference)
            if kind=='measured':
                with (out/'measured.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(slots,policy,kind,prompt['id'],repeat,round(timing['amortized_decode_ms_per_token_after_first'],3),'ms/token',flush=True)
            return row
        references={};blocked={}
        for phase,modes in (('primary',manifest['primary']),('secondary',manifest['secondary'])):
            if not modes:continue
            available=[]
            for policy in modes:
                try:
                    for prompt in manifest['prompts']:
                        ref=references.get(prompt['id'])
                        row=execute(policy,prompt,'correctness',-1,ref)
                        if policy=='demand':references[prompt['id']]=row
                    execute(policy,manifest['prompts'][0],'warmup',-1,references[manifest['prompts'][0]['id']])
                    available.append(policy)
                except Exception:
                    blocked[policy]=traceback.format_exc();write(out/'blocked.json',blocked)
                    if policy=='demand':raise
            if not available:
                write(out/(phase+'_complete.json'),dict(passed=False,policies=[],blocked=blocked))
                continue
            for repeat in range(manifest['repeats']):
                for pi,prompt in enumerate(manifest['prompts']):
                    offset=(pi+len(manifest['prompts'])*repeat)%len(available)
                    order=available[offset:]+available[:offset]
                    if repeat%2:order=order[::-1]
                    for policy in order:
                        execute(policy,prompt,'measured',repeat,references[prompt['id']])
            write(out/(phase+'_complete.json'),dict(passed=True,policies=available,blocked=blocked))
        if sweep:
            write(out/'memory_end.json',llm.llm_engine.collective_rpc('sweep_memory')[0])
            if blocked:raise RuntimeError(f'Sweep policies blocked: {list(blocked)}')
        write(out/'complete.json',dict(passed=True,seconds=time.time()-started,blocked=blocked))
    except BaseException:
        write(out/'failure.json',dict(traceback=traceback.format_exc()));raise
    finally:
        if llm is not None:llm.llm_engine.engine_core.shutdown()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--slots',type=int)
    parser.add_argument('--capacity-sweep',action='store_true',help='Prepare a fixed-KV, two-policy sweep')
    a=parser.parse_args()
    if a.prepare:prepare(a.output_dir,sweep=a.capacity_sweep)
    elif a.slots:run(a.output_dir,a.slots)
    else:
        for slots in (64,8):
            with (a.output_dir/f'slots{slots}.log').open('x') as log:
                completed=subprocess.run([os.sys.executable,'-m','residency.live_predictor_benchmark',
                    '--output-dir',str(a.output_dir),'--slots',str(slots)],stdout=log,stderr=subprocess.STDOUT)
            if completed.returncode:print('Capacity failed; saved exact error',slots,flush=True)


if __name__=='__main__':main()
