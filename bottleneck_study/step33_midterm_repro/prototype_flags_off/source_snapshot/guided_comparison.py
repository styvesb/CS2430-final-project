"""Approval-required three-mode correctness comparison; one model load, cold caches."""
import argparse
import json
import os
from pathlib import Path
from .eagle_smoke import EagleDiagnostics


class ComparisonWorker(EagleDiagnostics):
    def set_residency_comparison_mode(self, mode, preserve_cache=False):
        import torch
        if mode not in ('demand','observation','guided'):
            raise ValueError(mode)
        runner=self.model_runner
        execution=runner.get_model()._residency_execution
        assert not execution.scheduler.active
        execution.cache.drain_transfers(cold=not preserve_cache)
        torch.cuda.synchronize()
        os.environ['VLLM_RESIDENCY_GUIDED']='1' if mode=='guided' else '0'
        os.environ['VLLM_RESIDENCY_OBSERVE']='1' if mode=='observation' else '0'
        execution.configure_guidance(mode=='guided')
        tracker=runner._proposal_tracker()
        tracker.pending.clear();tracker.staged.clear();tracker.matched.clear();tracker.events.clear()
        tracker.requests.clear()
        if hasattr(tracker,'observer'):
            observer=tracker.observer
            observer.discard('comparison_reset')
            for key in observer.stats:observer.stats[key]=0
            observer.rejected.clear();observer.samples.clear()
        runner._residency_spec_stats=dict(proposals=0,proposed_tokens=0,verifications=0,
                                         verified_tokens=0,accepted_tokens=0,identity_readiness_ns=0)
        cache=execution.cache
        cache.tracker.reset_request(preserve_cache)
        if not preserve_cache:
            cache.resident.clear();cache.recency.clear();cache.clock=0
            cache.load_origin.clear()
        cache.peak_occupancy=len(cache.resident)
        for key in execution.store.timing:execution.store.timing[key]=0
        cache.hits=cache.misses=cache.loads=cache.evictions=0
        for key in execution.scheduler.metrics:execution.scheduler.metrics[key]=0
        for key in execution.lifecycle:execution.lifecycle[key]=0
        execution.fallback_reasons.clear();execution.executed_layers.clear()
        return dict(mode=mode,slots=execution.store.capacity,bytes=execution.store.allocated_bytes,
                    pointers=[b.data_ptr() for b in execution.store.buffers])


def run(checkpoint,draft,output):
    output.mkdir(parents=True,exist_ok=False)
    os.environ.update(VLLM_CPU_BACKED_EXPERTS='1',VLLM_CPU_EXPERT_CACHE_BYTES='75497472',
                      VLLM_RESIDENCY_PROPOSAL_IDENTITY='1',VLLM_RESIDENCY_OBSERVE='0',
                      VLLM_RESIDENCY_GUIDED='0')
    from vllm import LLM,SamplingParams
    config=dict(method='eagle3',model=str(draft),num_speculative_tokens=2,
                enable_adaptive_verification=False)
    llm=LLM(model=str(checkpoint),dtype='bfloat16',enforce_eager=True,max_num_seqs=1,
        max_model_len=64,max_num_batched_tokens=64,gpu_memory_utilization=.5,
        async_scheduling=False,enable_prefix_caching=False,kernel_config={'moe_backend':'triton'},
        seed=2430,speculative_config=config,
        worker_extension_cls='residency.guided_comparison.ComparisonWorker')
    reports={};initial=None
    for mode in ('demand','observation','guided'):
        setup=llm.llm_engine.collective_rpc('set_residency_comparison_mode',args=(mode,))
        if initial is None:initial=setup[0]
        assert setup[0]['pointers']==initial['pointers'] and setup[0]['bytes']==75497472
        prompt='The capital of France is'
        response=llm.generate([prompt],SamplingParams(temperature=0,max_tokens=12,seed=2430),use_tqdm=False)[0]
        generation=dict(prompt=prompt,text=response.outputs[0].text,token_ids=response.outputs[0].token_ids)
        (output/(mode+'_generation.json')).write_text(json.dumps(generation,indent=2)+'\n')
        diagnostics=llm.llm_engine.collective_rpc('get_eagle_residency_diagnostics')
        reports[mode]=dict(generation=generation,setup=setup,diagnostics=diagnostics)
        (output/(mode+'.json')).write_text(json.dumps(reports[mode],indent=2)+'\n')
        assert generation['text'].strip()
        for d in diagnostics:
            account=d['execution'];metrics=account['scheduler']
            assert account['cache_loads']==metrics['speculative_loads']+metrics['mandatory_loads']
            assert account['cache_misses']==metrics['mandatory_loads']
            assert metrics['mandatory_bytes']==metrics['mandatory_loads']*9437184
            assert metrics['speculative_bytes']==metrics['speculative_loads']*9437184
            if mode!='demand':
                observation=d['observation']
                assert observation['stats']['matching_verifications']==d['alignment_matched']>0
                assert observation['artifact_load_count']==1 and not observation['pending']
            if mode=='guided':
                assert account['lifecycle']['guided_passes']==d['alignment_matched']
                assert account['lifecycle']['guided_passes']>0 and metrics['speculative_loads']>0
            else:assert metrics['speculative_loads']==0
        print(json.dumps(dict(mode=mode,text=generation['text'],execution=diagnostics[0]['execution'])),flush=True)
    same=all(r['generation']['token_ids']==reports['demand']['generation']['token_ids'] for r in reports.values())
    (output/'summary.json').write_text(json.dumps(dict(same_output_tokens=same,
        modes=list(reports),cache_bytes=75497472,errors=[] if same else ['Output tokens differ']),indent=2)+'\n')
    assert same,'Output token mismatch; investigate before claiming correctness'


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=Path('models/qwen3-target'))
    p.add_argument('--draft',type=Path,default=Path('models/eagle3-draft'))
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();run(a.checkpoint,a.draft,a.output_dir)
