"""Frozen C4F four-way pilot. Two startups; no profiler or async timing events."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from .performance_eval import load_plan,request,MeasurementWorker
from .measurement import audit_accounting

class BenchmarkWorker(MeasurementWorker):
    def benchmark_snapshot(self):
        execution=self.model_runner.get_model()._residency_execution
        backend=execution.cache.transfer_backend
        return dict(transfer_mode=execution.transfer_mode,resident_keys=sorted(execution.cache.resident),
            state=backend.lifecycle.snapshot() if backend else None,
            metrics_disabled=backend is None or backend.metrics is None,
            profiler_disabled=backend is None or not getattr(backend,'profile_ranges',False))

    def benchmark_diagnostics(self):
        e=self.model_runner.get_model()._residency_execution
        e.cache.drain_transfers()
        return dict(measurement=self.get_measurement_diagnostics(),transfer=self.benchmark_snapshot())


def prepare(root):
    root.mkdir(parents=True,exist_ok=False)
    base_path=Path('experiments/capacity_plans_v1/slots64.v1.json')
    base=load_plan(base_path)
    m=dict(protocol='c4f-v1',base=base,repeats=5,cache_policy='cold primer then retained warm cache',
        transfer_modes=['sync','async'],instrumentation='async metrics and profiler disabled',
        orders={mode:[(['demand','guided'] if (r+(mode=='async'))%2==0 else ['guided','demand'])
                      for r in range(5)] for mode in ('sync','async')},
        baseline_project='d560b8e',baseline_vllm='8f444cc',base_manifest_sha256=hashlib.sha256(base_path.read_bytes()).hexdigest())
    m['artifacts_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path('models/qwen3-target/config.json'),Path('models/qwen3-target/model.safetensors.index.json'),Path('models/eagle3-draft/config.json'),Path('experiments/residency_ridge_alpha10000_v1/draft_ridge.npz'))}
    (root/'manifest.json').write_text(json.dumps(m,indent=2)+'\n')
    (root/'manifest.sha256').write_text(hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest()+'\n')


def plan(root):
    path=root/'manifest.json'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==(root/'manifest.sha256').read_text().strip()
    m=json.loads(path.read_text());base=load_plan(Path('experiments/capacity_plans_v1/slots64.v1.json'))
    assert m['base']==base and m['repeats']==5 and m['protocol']=='c4f-v1'
    assert m['transfer_modes']==['sync','async']
    for path,digest in m['artifacts_sha256'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    for mode in ('sync','async'):
        expected=[(['demand','guided'] if (r+(mode=='async'))%2==0 else ['guided','demand']) for r in range(5)]
        assert m['orders'][mode]==expected
    return m


def work(row):
    return tuple(row['diagnostics']['measurement']['speculation'][k] for k in
                 ('proposals','proposed_tokens','verifications','verified_tokens','accepted_tokens'))


def validate(row,reference=None):
    d=row['diagnostics'];e=d['measurement']['execution'];t=d['transfer']
    audit_accounting(e,e['expert_slot_bytes'])
    assert e['cache_capacity']==e['peak_occupancy']==64 and e['cache_allocated_bytes']==603979776
    assert d['measurement']['expert_gpu_bytes']==0 and d['measurement']['layers']==list(range(48))
    assert row['timing']['output_tokens']==len(row['token_ids'])==24
    assert t['metrics_disabled'] and t['profiler_disabled']
    state=t['state']
    if state:
        assert state['pending']==state['readers']==state['retained_predecessors']==0
        assert state['counts']['submitted']==state['counts']['completed']
    if reference:
        assert row['token_ids']==reference['token_ids'] and work(row)==work(reference)


def child(root,mode):
    m=plan(root);b=m['base'];out=root/mode;out.mkdir(exist_ok=False)
    provenance=dict(project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        vllm_commit=subprocess.check_output(['git','-C','runtime/vllm','rev-parse','HEAD'],text=True).strip(),
        dirty=subprocess.check_output(['git','status','--porcelain'],text=True),
        harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        manifest_sha256=hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),
        unavailable_metrics=['ready-cache-hit split','FIFO backlog','peak outstanding transfers','exact async host blocking breakdown'],
        reason='C4E event/scan metrics disabled during latency measurement; C4B observations and C1 lifecycle remain enabled')
    assert provenance['vllm_commit'].startswith('8f444cc')
    # Allow the harness/docs commit itself while freezing research runtime source.
    subprocess.run(['git','merge-base','--is-ancestor','d560b8e','HEAD'],check=True)
    subprocess.run(['git','diff','--quiet','d560b8e','--','residency',
                    ':(exclude)residency/async_benchmark.py'],check=True)
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        assert os.getenv(key)=='4'
    os.environ.update(VLLM_CPU_BACKED_EXPERTS='1',VLLM_CPU_EXPERT_CACHE_SLOTS='64',
        VLLM_CPU_EXPERT_CACHE_BYTES=str(b['cache_bytes']),VLLM_RESIDENCY_TRANSFER_MODE=mode,
        VLLM_RESIDENCY_ASYNC_METRICS='0',VLLM_RESIDENCY_PREFETCH_BUDGET='8',
        VLLM_RESIDENCY_PROPOSAL_IDENTITY='1',VLLM_RESIDENCY_GUIDED='0',VLLM_RESIDENCY_OBSERVE='0')
    from vllm import LLM,SamplingParams
    from vllm.sampling_params import RequestOutputKind
    llm=LLM(model='models/qwen3-target',dtype='bfloat16',enforce_eager=True,max_num_seqs=1,
        max_model_len=b['max_model_len'],max_num_batched_tokens=b['max_num_batched_tokens'],
        gpu_memory_utilization=.5,async_scheduling=False,enable_prefix_caching=False,
        kernel_config={'moe_backend':'triton'},seed=2430,
        speculative_config=dict(method='eagle3',model='models/eagle3-draft',num_speculative_tokens=2,
                                enable_adaptive_verification=False),
        worker_extension_cls='residency.async_benchmark.BenchmarkWorker')
    prompt=b['prompts'][0]['prompt'];pointers=None;reference=None
    external_reference=None
    if mode=='async':external_reference=json.loads((root/'sync/measured.jsonl').read_text().splitlines()[0])
    def reset(guidance,warm=False):
        result=llm.llm_engine.collective_rpc('set_residency_comparison_mode',args=(guidance,warm))[0]
        nonlocal pointers
        if pointers is None:pointers=result['pointers']
        assert result['pointers']==pointers
        snapshot=llm.llm_engine.collective_rpc('benchmark_snapshot')[0]
        assert snapshot['transfer_mode']==mode and snapshot['metrics_disabled'] and snapshot['profiler_disabled']
        assert len(snapshot['resident_keys'])==(64 if warm else 0)
        if snapshot['state']:
            assert snapshot['state']['pending']==snapshot['state']['readers']==0
        return snapshot
    def run(guidance,kind,repeat,tokens,start):
        params=SamplingParams(temperature=0,max_tokens=tokens,seed=2430,output_kind=RequestOutputKind.CUMULATIVE)
        response,timing=request(llm,prompt,params)
        record=dict(transfer_mode=mode,guidance=guidance,kind=kind,repeat=repeat,
            prompt_id=b['prompts'][0]['id'],token_ids=response.outputs[0].token_ids,
            text=response.outputs[0].text,timing=timing,start=start)
        # Save final output BEFORE diagnostics, including failures later in the RPC.
        with (out/'generations.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        record['diagnostics']=llm.llm_engine.collective_rpc('benchmark_diagnostics')[0]
        assert record['diagnostics']['measurement']['execution']['cache_pointers']==pointers
        with (out/'all_requests.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        return record
    for guidance in ('demand','guided'):
        run(guidance,'warmup',-1,12,reset(guidance))
    for repeat,order in enumerate(m['orders'][mode]):
        for guidance in order:
            primer=run(guidance,'primer',repeat,24,reset(guidance))
            validate(primer,reference or external_reference)
            start=reset(guidance,True)
            row=run(guidance,'measured',repeat,24,start)
            validate(row,reference or external_reference)
            if reference is None:reference=row
            with (out/'measured.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(mode,guidance,repeat,round(row['timing']['request_latency_ms'],3),'ms',flush=True)
    llm.llm_engine.engine_core.shutdown()
    (out/'complete.json').write_text(json.dumps(dict(passed=True,measured=10,requests=22))+'\n')


def analyze(root):
    rows=[]
    for mode in ('sync','async'):
        assert json.loads((root/mode/'complete.json').read_text())['passed']
        rows.extend(json.loads(line) for line in (root/mode/'measured.jsonl').read_text().splitlines())
    assert len(rows)==20
    for r in rows:validate(r,rows[0])
    groups={};labels={'A':('sync','demand'),'B':('async','demand'),'C':('sync','guided'),'D':('async','guided')}
    for label,(mode,guidance) in labels.items():
        selected=sorted([r for r in rows if r['transfer_mode']==mode and r['guidance']==guidance],key=lambda r:r['repeat'])
        values=[r['timing']['request_latency_ms'] for r in selected]
        groups[label]=dict(latency_ms=values,mean_ms=statistics.mean(values),median_ms=statistics.median(values),
            stdev_ms=statistics.stdev(values),min_ms=min(values),max_ms=max(values),
            ttft_ms=[r['timing']['ttft_ms'] for r in selected])
    comparisons={}
    for x,y in (('B','A'),('D','C'),('D','B'),('C','A')):
        a=groups[x];b=groups[y]
        comparisons[x+'_vs_'+y]=dict(median_percent_change=100*(a['median_ms']/b['median_ms']-1),
            median_speedup_ratio=b['median_ms']/a['median_ms'],
            paired_by_repeat_percent=[100*(v/w-1) for v,w in zip(a['latency_ms'],b['latency_ms'])])
    result=dict(passed=True,groups=groups,comparisons=comparisons,measured=20,
        pairing_limit='Guidance pairs within each startup; transfer-mode comparisons are across sequential startups, not randomized pairs')
    (root/'statistics.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--prepare',action='store_true');p.add_argument('--analyze',action='store_true')
    p.add_argument('--mode',choices=('sync','async'));a=p.parse_args()
    if a.prepare:prepare(a.output_dir)
    elif a.analyze:analyze(a.output_dir)
    elif a.mode:child(a.output_dir,a.mode)
    else:
        plan(a.output_dir)
        for mode in ('sync','async'):
            with (a.output_dir/(mode+'.log')).open('x') as log:
                completed=subprocess.run([sys.executable,'-m','residency.async_benchmark','--mode',mode,
                    '--output-dir',str(a.output_dir)],stdout=log,stderr=subprocess.STDOUT)
            if completed.returncode:raise RuntimeError(f'{mode} failed: stop without retry')
        analyze(a.output_dir)

if __name__=='__main__':main()
