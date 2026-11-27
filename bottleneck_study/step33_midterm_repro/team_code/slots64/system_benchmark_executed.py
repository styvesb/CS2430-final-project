"""VPR fixed-workload, correctness-gated, CPU/GPU system benchmark.

No collector or training calls. Oracle routing references are benchmark fixtures,
not predictor training data. One model startup per cache capacity.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
import traceback

import numpy as np
from .async_benchmark import BenchmarkWorker,work
from .oracle_benchmark import OracleWorker,oracle_expectations,check_oracle
from .measurement import audit_accounting

MODES=('demand','old_ridge','new_ridge','new_mlp','oracle','belady')
HEADS={'old_ridge':'experiments/residency_ridge_alpha10000_v1/draft_ridge.npz',
       'new_ridge':'experiments/vpr_prediction_scaling_20261106_v2/1463/ridge_best.npz',
       'new_mlp':'experiments/vpr_prediction_scaling_20261106_v2/1463/mlp_best.npz'}
PROMPTS=[
 ('arithmetic','A field station has 17 sealed trays with 23 samples each. Researchers discard 29 samples and divide the rest equally among seven teams. Explain how many samples remain and whether the division is exact.'),
 ('code','Write a Python function that merges overlapping half-open integer intervals while preserving gaps. Explain the treatment of touching endpoints and give two illustrative tests.'),
 ('systems','Compare a write-through cache with a write-back cache for a small battery-powered environmental logger. Discuss what happens after sudden power loss.'),
 ('language','Rewrite this notice so a new laboratory assistant can understand it: "Prior to commencing calibration, ascertain that all apertures are unobstructed and document ambient conditions." Explain two changes.'),
 ('reasoning','Three sealed boxes are marked red, blue, and mixed. Every label is wrong. Each box contains only red beads, only blue beads, or both. Describe how one sampled bead can identify every box.'),
 ('science','Why can a metal handrail feel colder than a wooden handrail when both have spent the night in the same unheated room? Distinguish temperature from heat flow.'),
 ('planning','A neighborhood archive can digitize only 120 pages each afternoon. It has 310 letters, 165 receipts, and 85 notebook pages, each one page long. Design a four-afternoon schedule that completes the work and explain its spare capacity.'),
 ('long_systems','Design a compact monitoring protocol for a remote river sensor. The sensor wakes every ten minutes, measures temperature and water level, and can transmit at most 80 bytes per wake. Wireless connectivity is intermittent. The base station sometimes receives duplicate or out-of-order messages. The sensor has a small flash log and its clock drifts over several days. Maintenance visits occur monthly, so a protocol must recover after both device reboot and base-station restart. Describe message fields, sequence numbering, timestamp handling, acknowledgments, and how to avoid silently losing readings. Explain one tradeoff between battery use and reliability. Do not assume a reliable continuous connection.'),
 ('long_analysis','An engineering team compares two database designs for a museum catalog. The catalog stores objects, restoration events, loans, and photographs. Curators frequently search by approximate creation date and material. Registrars need an exact history of which institution held each object on a given day. New photographs are added daily, while object descriptions are corrected slowly. A restoration event may involve several objects and several conservators, and corrections to past records must remain auditable. Suggest a normalized relational design, identify two useful indexes, and explain how you would represent uncertain historical dates without inventing precision. State one query that should be tested before adopting the design.'),
 ('short','Explain why a checksum alone cannot authenticate a message from an unknown sender.')]


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()


def write(path,value):
    temporary=Path(str(path)+'.tmp');temporary.write_text(json.dumps(value,indent=2)+'\n');os.replace(temporary,path)


def prepare(root):
    root.mkdir(parents=True,exist_ok=False)
    from prompts.validate_workload import normalize,load_tokenizer
    with np.load('experiments/vpr_merged_20261106_v1/eagle3_expert_demand_v3.npz',allow_pickle=False) as d:
        rows=[json.loads(line) for line in str(d['workload_rows_json']).splitlines()]
    old={normalize(r['prompt']) for r in rows}
    tokenizer=load_tokenizer(Path('models/qwen3-target/tokenizer.json'))
    prompts=[dict(id=f'system_20261106_{i:02d}',category=kind,prompt=text,
                  input_tokens=len(tokenizer.encode(text,add_special_tokens=False).ids))
             for i,(kind,text) in enumerate(PROMPTS)]
    assert len({normalize(p['prompt']) for p in prompts})==10
    assert not old & {normalize(p['prompt']) for p in prompts}
    assert max(p['input_tokens'] for p in prompts)+24<512
    artifacts={name:dict(path=str(Path(path).resolve()),sha256=sha(path)) for name,path in HEADS.items()}
    m=dict(protocol='vpr-system-20261106-v1',prompts=prompts,repeats=3,modes=MODES,slots=[64,8],
           max_tokens=24,warmups_per_mode=1,cache_state='cold before each request; prefix caching disabled',
           seed=2430,gamma=2,threads=4,max_model_len=512,max_num_batched_tokens=512,
           temperature=0,ignore_eos=True,transfer_mode='async',top_k=8,lookahead=4,
           execution_tracing=False,profiler=False,async_cuda_event_metrics=False,
           artifacts=artifacts,ranking='score descending then expert ID ascending; legacy residency tie disabled explicitly',
           ordering='six-mode cyclic rotations across prompt/repeat, reverse on odd repetition',
           resource_ceiling_seconds=7200,head_training_dataset_sha256=sha('experiments/vpr_merged_20261106_v1/eagle3_expert_demand_v3.npz'),
           source_sha256=sha(__file__))
    m['model_metadata_sha256']={str(p):sha(p) for p in [Path('models/qwen3-target/config.json'),
        Path('models/qwen3-target/model.safetensors.index.json'),Path('models/eagle3-draft/config.json')]}
    write(root/'manifest.json',m)
    (root/'manifest.sha256').write_text(sha(root/'manifest.json')+'\n')
    paths=sorted(Path('residency').glob('*.py'))
    write(root/'source_hashes.json',{str(p):sha(p) for p in paths})
    snapshot=root/'source_snapshot';snapshot.mkdir()
    for path in paths:(snapshot/path.name).write_bytes(path.read_bytes())
    print(json.dumps(dict(prompts=10,repeats=3,measured_requests_full_matrix=360,input_tokens=[p['input_tokens'] for p in prompts])))


class SystemWorker(BenchmarkWorker):
    # Reuse the independently checked legality/next-use gate at both capacities.
    set_belady_audit=OracleWorker.set_belady_audit

    def set_system_mode(self,mode,path,artifacts):
        from . import execution_trace as xt
        from .artifact import RidgeArtifact,MLPArtifact
        from .observation import RidgeObserver
        from .oracle import OracleTrace
        from .belady import FutureAccessIndex,validate_live_configuration
        assert not xt.active() and os.getenv('VPR_TRACE_EXECUTION','0')=='0'
        e=self.model_runner.get_model()._residency_execution
        assert e.transfer_mode=='async' and e.cache.capacity in (8,64) and not e.scheduler.active
        e.cache.drain_transfers();e.oracle_trace=e.scheduler.oracle_trace=None
        for name in ('VLLM_RESIDENCY_ORACLE_RECORD','VLLM_RESIDENCY_ORACLE_REPLAY'):os.environ.pop(name,None)
        # Disable guidance first so no legacy implicit checkpoint load can occur.
        setup=self.set_residency_comparison_mode('demand',False)
        tracker=self.model_runner._proposal_tracker()
        if not hasattr(self,'_heads'):
            self._heads={}
            for name,artifact in artifacts.items():
                predictor=(MLPArtifact if name=='new_mlp' else RidgeArtifact)(artifact['path'],expected_sha256=artifact['sha256'])
                observer=RidgeObserver(predictor);observer.artifact_load_count=1;observer.artifact_sha256=artifact['sha256']
                self._heads[name]=observer
        if mode in self._heads:
            tracker.observer=self._heads[mode]
            observer=tracker.observer;observer.mailbox.discard()
            for key in observer.stats:observer.stats[key]=0
            observer.rejected.clear();observer.samples.clear()
        if mode in ('oracle','belady','record'):
            if mode=='record': trace=OracleTrace(path,'record')
            else:
                if not hasattr(self,'_oracles'):self._oracles={}
                if path not in self._oracles:
                    # Load the future index once at a drained setup boundary.
                    os.environ['VLLM_RESIDENCY_EVICTION_POLICY']='default'
                    self._oracles[path]=OracleTrace(path,'replay')
                trace=self._oracles[path]
                if mode=='belady' and trace.future_index is None:
                    trace.future_index=FutureAccessIndex.from_records(trace.records,capacity=e.cache.capacity)
                if mode=='belady':assert trace.future_index.capacity==e.cache.capacity
                trace.reset()
            os.environ['VLLM_RESIDENCY_ORACLE_RECORD' if mode=='record' else 'VLLM_RESIDENCY_ORACLE_REPLAY']=path
            e.oracle_trace=e.scheduler.oracle_trace=trace
        policy='belady' if mode=='belady' else 'default'
        if mode=='belady':validate_live_configuration(e.cache.capacity,48,8)
        e.scheduler.eviction_policy=policy;os.environ['VLLM_RESIDENCY_EVICTION_POLICY']=policy
        e.scheduler.score_tie_rule='expert_id'
        guided=mode not in ('demand','record')
        os.environ['VLLM_RESIDENCY_GUIDED']='1' if guided else '0'
        e.configure_guidance(guided)
        self.model_runner._proposal_tracker()
        assert len(e.cache.resident)==0
        return dict(setup=setup,snapshot=self.benchmark_snapshot(),oracle=e.oracle_trace.diagnostics() if e.oracle_trace else None,
                    predictor=mode if mode in self._heads else None,score_tie_rule=e.scheduler.score_tie_rule,
                    belady_index_capacity=e.oracle_trace.future_index.capacity if mode=='belady' else None,
                    belady_index_epochs=e.oracle_trace.future_index.epochs if mode=='belady' else None)

    def system_diagnostics(self):
        d=self.benchmark_diagnostics()
        tracker=self.model_runner._proposal_tracker()
        d['matching_proposal_identities']=len([x for x in tracker.events if x.get('matched')])
        return d


def validate(row,reference=None,expected=None):
    d=row['diagnostics']['measurement'];e=d['execution'];m=e['scheduler'];slots=row['slots']
    audit_accounting(e,e['expert_slot_bytes'])
    assert e['cache_capacity']==slots and e['peak_occupancy']<=slots
    assert e['transfer_mode']=='async' and e['cache_allocated_bytes']==slots*9437184
    assert d['layers']==list(range(48)) and d['expert_gpu_bytes']==0
    assert e['lifecycle']['resets']==0 and not e['async_lifecycle']['pending'] and not e['async_lifecycle']['readers']
    assert len(row['token_ids'])==row['timing']['output_tokens']==24
    assert row['start']['snapshot']['metrics_disabled'] and row['start']['snapshot']['profiler_disabled']
    if reference is not None:
        assert row['token_ids']==reference['token_ids'],'Generation differs across policies'
        assert work(row)==work(reference),'Speculative work differs across policies'
    if row['mode'] in HEADS:
        p=d['prediction'];s=p['stats'];supported=row['diagnostics']['matching_proposal_identities']
        assert supported>0 and s['matching_verifications']==e['lifecycle']['guided_passes']==supported
        assert s['predictions']>=supported and p['artifact_load_count']==1 and not p['pending']
        assert not p['rejected'].get('invalid_features',0) and not p['rejected'].get('missing_or_mismatched',0)
        assert m['speculative_loads']>0,'Guidance was computed but never admitted'
        forwards=e['load_lifecycle']['counts']['completed_passes']
        unsupported=d['speculation']['verifications']-supported
        reasons={k:v for k,v in [('prefill',forwards-d['speculation']['verifications']),('missing_or_mismatched_prediction',unsupported)] if v}
        assert e['fallback_reasons']==reasons,'Unexpected demand-only fallback'
    elif row['mode'] in ('demand','record'):
        assert m['speculative_loads']==0
    elif expected is not None:
        check_oracle(row,row['start']['oracle'],expected)
        if row['mode']=='belady':assert m['belady_lookup_calls']>0


def run(root,slots):
    assert sha(root/'manifest.json')==(root/'manifest.sha256').read_text().strip(),'Manifest changed'
    for path,expected in json.loads((root/'source_hashes.json').read_text()).items():
        assert sha(path)==expected,f'Frozen runtime source changed: {path}'
    for path,expected in json.loads((root/'manifest.json').read_text())['model_metadata_sha256'].items():
        assert sha(path)==expected,f'Model metadata changed: {path}'
    m=json.loads((root/'manifest.json').read_text());out=root/f'slots{slots}';out.mkdir(exist_ok=False)
    override_path=root/'resource_policy_override.json'
    unlimited=override_path.exists() and json.loads(override_path.read_text()).get('resource_limit_disabled') is True
    write(out/'execution_provenance.json',dict(source_sha256=sha(__file__),manifest_sha256=sha(root/'manifest.json'),
          resource_limit_disabled=unlimited,resource_override_sha256=sha(override_path) if override_path.exists() else None))
    (out/'system_benchmark_executed.py').write_bytes(Path(__file__).read_bytes())
    if not (root/'resource_clock.json').exists():write(root/'resource_clock.json',dict(started_unix=time.time()))
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):assert os.getenv(key)=='4'
    os.environ.update(VPR_TRACE_EXECUTION='0',VLLM_CPU_BACKED_EXPERTS='1',VLLM_CPU_EXPERT_CACHE_SLOTS=str(slots),
        VLLM_CPU_EXPERT_CACHE_BYTES=str(slots*9437184),VLLM_RESIDENCY_TRANSFER_MODE='async',VLLM_RESIDENCY_ASYNC_METRICS='0',
        VLLM_RESIDENCY_PREFETCH_BUDGET='8',VLLM_RESIDENCY_PROPOSAL_IDENTITY='1',VLLM_RESIDENCY_GUIDED='0',
        VLLM_RESIDENCY_OBSERVE='0',VLLM_RESIDENCY_EVICTION_POLICY='default')
    for key in ('VLLM_RESIDENCY_ORACLE_RECORD','VLLM_RESIDENCY_ORACLE_REPLAY','CS2430_TRACE_DIR'):os.environ.pop(key,None)
    from vllm import LLM,SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from .performance_eval import request
    startup=time.perf_counter();llm=None
    try:
        llm=LLM(model='models/qwen3-target',dtype='bfloat16',enforce_eager=True,max_num_seqs=1,
            max_model_len=512,max_num_batched_tokens=512,gpu_memory_utilization=.5,async_scheduling=False,
            enable_prefix_caching=False,kernel_config={'moe_backend':'triton'},seed=2430,
            speculative_config=dict(method='eagle3',model='models/eagle3-draft',num_speculative_tokens=2,enable_adaptive_verification=False),
            worker_extension_cls='residency.system_benchmark.SystemWorker')
        startup_seconds=time.perf_counter()-startup
        params=SamplingParams(temperature=0,max_tokens=24,ignore_eos=True,seed=2430,output_kind=RequestOutputKind.CUMULATIVE)
        def execute(mode,prompt,kind,repeat,path,reference=None,expected=None,audit=False):
            start=llm.llm_engine.collective_rpc('set_system_mode',args=(mode,str(path.resolve()),m['artifacts']))[0]
            if audit:llm.llm_engine.collective_rpc('set_belady_audit',args=(True,))
            request_started_unix=time.time()
            response,timing=request(llm,prompt['prompt'],params)
            request_finished_unix=time.time()
            row=dict(mode=mode,slots=slots,prompt_id=prompt['id'],kind=kind,repeat=repeat,timing=timing,
                     token_ids=response.outputs[0].token_ids,text=response.outputs[0].text,start=start,transfer_mode='async',
                     request_started_unix=request_started_unix,request_finished_unix=request_finished_unix)
            with (out/'generations.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            row['diagnostics']=llm.llm_engine.collective_rpc('system_diagnostics')[0]
            if audit:row['victim_audit']=llm.llm_engine.collective_rpc('set_belady_audit',args=(False,))[0]
            with (out/'requests.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            validate(row,reference,expected)
            if audit:
                a=row['victim_audit'];assert a['belady_checks']>0 and a['legal_checks']>=a['belady_checks']
                assert a['passes']==list(range(expected['supported']))
            print(slots,mode,kind,prompt['id'],repeat,round(timing['request_latency_ms'],2),'ms',flush=True)
            return row
        # All three required smoke generations precede any measured request.
        smoke=[]
        for mode in ('demand','new_ridge','new_mlp'):
            row=execute(mode,m['prompts'][0],'smoke',-1,out/'unused',smoke[0] if smoke else None)
            smoke.append(row)
        write(out/'smoke_passed.json',dict(passed=True,startup_seconds=startup_seconds,
            latencies_seconds=[r['timing']['request_latency_ms']/1000 for r in smoke]))
        # Explicit conservative projection: full 360 measured + 12 mode warmups
        # + 20 recording and 40 oracle correctness fixtures, times long-prompt
        # reserve 1.5 and 8-slot reserve 1.2. Stop before matrix if unreasonable.
        worst=max(r['timing']['request_latency_ms']/1000 for r in smoke)
        estimate=worst*(360+12+20+40)*1.5*1.2+2*startup_seconds
        write(out/'resource_estimate.json',dict(smoke_worst_seconds=worst,full_matrix_estimated_seconds=estimate,
            ceiling_seconds=m['resource_ceiling_seconds'],method='432 generations times worst smoke latency times 1.5 prompt-length and 1.2 capacity reserve, plus two startups',
            dollar_cost='not estimated: region and purchase option not established'))
        print('RESOURCE_ESTIMATE',estimate,'seconds; ceiling',m['resource_ceiling_seconds'],flush=True)
        remaining=m['resource_ceiling_seconds']-(time.time()-json.loads((root/'resource_clock.json').read_text())['started_unix'])
        capacity_estimate=worst*216*1.5+startup_seconds
        write(out/'capacity_scope.json',dict(slots=slots,measured_requests=180,prompts=10,repetitions=3,
            capacity_estimated_seconds=capacity_estimate,remaining_global_budget_seconds=remaining,
            full_projection_exceeds_budget=estimate>m['resource_ceiling_seconds'],
            priority='64 slots first; re-estimate 8 slots from its own smoke and remaining budget'))
        if not unlimited and capacity_estimate>remaining:
            write(out/'stopped_before_matrix.json',dict(reason='Capacity matrix exceeds remaining declared two-hour global ceiling',estimate_seconds=capacity_estimate));return
        references={};expectations={};traces={}
        trace_dir=out/'oracle_references';trace_dir.mkdir()
        for prompt in m['prompts']:
            path=trace_dir/(prompt['id']+'.jsonl');traces[prompt['id']]=path
            row=execute('record',prompt,'oracle_fixture',-1,path)
            expected=oracle_expectations(row,path);references[prompt['id']]=row;expectations[prompt['id']]=expected
            execute('oracle',prompt,'correctness',-1,path,row,expected)
            execute('belady',prompt,'correctness',-1,path,row,expected,audit=True)
        write(out/'correctness_passed.json',dict(passed=True,prompts=10,modes=list(MODES),slots=slots))
        for mode in MODES:
            p=m['prompts'][0];execute(mode,p,'warmup',-1,traces[p['id']],references[p['id']],expectations[p['id']])
        measured=[];start_matrix=time.perf_counter()
        for repeat in range(3):
            for pi,prompt in enumerate(m['prompts']):
                offset=(pi+10*repeat)%6;order=list(MODES[offset:]+MODES[:offset])
                if repeat%2:order.reverse()
                for mode in order:
                    if not unlimited and time.time()-json.loads((root/'resource_clock.json').read_text())['started_unix']>m['resource_ceiling_seconds']:
                        raise RuntimeError('Resource wall-clock ceiling reached; partial matrix preserved')
                    row=execute(mode,prompt,'measured',repeat,traces[prompt['id']],references[prompt['id']],expectations[prompt['id']])
                    measured.append(row)
                    with (out/'measured.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        groups={}
        for mode in MODES:
            rows=[r for r in measured if r['mode']==mode];values=[r['timing']['request_latency_ms'] for r in rows]
            groups[mode]=dict(n=len(rows),median_ms=statistics.median(values),mean_ms=statistics.mean(values),
                prompt_medians={p['id']:statistics.median(r['timing']['request_latency_ms'] for r in rows if r['prompt_id']==p['id']) for p in m['prompts']})
        write(out/'statistics.json',groups);write(out/'complete.json',dict(passed=True,measured=len(measured),startups=1))
    except BaseException:
        write(out/'failure.json',dict(traceback=traceback.format_exc()));raise
    finally:
        if llm is not None:llm.llm_engine.engine_core.shutdown()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--prepare',action='store_true');p.add_argument('--slots',type=int,choices=(8,64));a=p.parse_args()
    if a.prepare:prepare(a.output_dir)
    elif a.slots:run(a.output_dir,a.slots)
    else:p.error('Choose --prepare or --slots')
