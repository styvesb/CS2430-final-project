"""C4E bounded correctness and optional profiler capture; never a benchmark."""
import argparse
import json
import os
from pathlib import Path
from .async_inference_smoke import AsyncSmokeWorker

class InstrumentationWorker(AsyncSmokeWorker):
    def metric_start(self):
        backend=self.model_runner.get_model()._residency_execution.cache.transfer_backend
        return dict(metrics=backend.metrics.snapshot(),lifecycle=backend.lifecycle.snapshot())

    def profile_begin(self):
        import torch
        self._vpr_profile=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                          torch.profiler.ProfilerActivity.CUDA])
        self.model_runner.get_model()._residency_execution.cache.transfer_backend.profile_ranges=True
        self._vpr_profile.start()

    def profile_end(self,path):
        self._vpr_profile.stop();self._vpr_profile.export_chrome_trace(path)
        backend=self.model_runner.get_model()._residency_execution.cache.transfer_backend
        backend.profile_ranges=False
        return dict(compute_stream_pointer=backend.compute_stream.cuda_stream,
                    transfer_stream_pointer=backend.transfer_stream.cuda_stream)


def run(output,mode,reference=None):
    output.mkdir(parents=True,exist_ok=False)
    os.environ.update(VLLM_CPU_BACKED_EXPERTS='1',VLLM_CPU_EXPERT_CACHE_SLOTS='64',
        VLLM_CPU_EXPERT_CACHE_BYTES=str(64*9437184),VLLM_RESIDENCY_TRANSFER_MODE=mode,
        VLLM_RESIDENCY_ASYNC_METRICS='1' if mode=='async' else '0',
        VLLM_RESIDENCY_PREFETCH_BUDGET='8',VLLM_RESIDENCY_PROPOSAL_IDENTITY='1',
        VLLM_RESIDENCY_GUIDED='0',VLLM_RESIDENCY_OBSERVE='0')
    from vllm import LLM,SamplingParams
    llm=LLM(model='models/qwen3-target',dtype='bfloat16',enforce_eager=True,max_num_seqs=1,
        max_model_len=64,max_num_batched_tokens=64,gpu_memory_utilization=.5,async_scheduling=False,
        enable_prefix_caching=False,kernel_config={'moe_backend':'triton'},seed=2430,
        speculative_config=dict(method='eagle3',model='models/eagle3-draft',num_speculative_tokens=2,
                                enable_adaptive_verification=False),
        worker_extension_cls='residency.async_instrumentation_smoke.InstrumentationWorker')
    baseline=json.loads(reference.read_text()) if reference else None
    reports={};pointers=None
    cases=[('demand',False),('guided',False)]
    if mode=='async':cases += [('demand',True),('guided',True)]
    for guidance,profile in cases:
        label=guidance+('_profile' if profile else '')
        setup=llm.llm_engine.collective_rpc('set_residency_comparison_mode',args=(guidance,False))[0]
        if pointers is None:pointers=setup['pointers']
        assert pointers==setup['pointers']
        start_snapshot=llm.llm_engine.collective_rpc('metric_start')[0] if mode=='async' else None
        if profile:llm.llm_engine.collective_rpc('profile_begin')
        response=llm.generate(['The capital of France is'],SamplingParams(temperature=0,
            max_tokens=24,seed=2430),use_tqdm=False)[0]
        gen=dict(text=response.outputs[0].text,token_ids=response.outputs[0].token_ids)
        (output/(label+'_generation.json')).write_text(json.dumps(gen,indent=2)+'\n')
        streams=llm.llm_engine.collective_rpc('profile_end',args=(str((output/(label+'_trace.json')).resolve()),))[0] if profile else None
        d=llm.llm_engine.collective_rpc('async_smoke_diagnostics')[0]
        assert d['execution']['cache_pointers']==pointers
        record=dict(generation=gen,diagnostics=d,streams=streams,profile_instrumented=profile,
                    start_snapshot=start_snapshot)
        reports[label]=record
        (output/(label+'.json')).write_text(json.dumps(record,indent=2)+'\n')
        if baseline:
            ref=baseline[guidance]
            assert gen['token_ids']==ref['generation']['token_ids']
            for key in ('proposals','proposed_tokens','verifications','verified_tokens','accepted_tokens'):
                assert d['speculation'][key]==ref['diagnostics']['speculation'][key],key
        if mode=='async':
            m=d['execution']['async_metrics'];c=m['counts']
            assert m['outstanding']==0 and m['retained_records']<=64
            assert c.get('mandatory_submitted',0)==c.get('mandatory_completed',0)
            assert c.get('speculative_submitted',0)==c.get('speculative_completed',0)
            assert c.get('cuda_failures',0)==0
        print(mode,label,'passed',flush=True)
        (output/'requests.json').write_text(json.dumps(reports,indent=2)+'\n')
    llm.llm_engine.engine_core.shutdown()
    (output/'summary.json').write_text(json.dumps(dict(passed=True,mode=mode,
        async_at_construction=mode=='async',cases=list(reports)),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('sync','async'),required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--reference',type=Path)
    a=p.parse_args();run(a.output_dir,a.mode,a.reference)
