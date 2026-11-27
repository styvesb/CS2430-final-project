"""C4D correctness only: one load, sync references and two async requests."""
import argparse
import json
import os
from pathlib import Path
from .guided_comparison import ComparisonWorker

class AsyncSmokeWorker(ComparisonWorker):
    def enable_async_transfers(self):
        execution=self.model_runner.get_model()._residency_execution
        assert not execution.scheduler.active and not execution.cache.resident
        execution.cache.transfer_backend=execution.store.open_transfer_backend('async')
        execution.transfer_mode='async'
        return execution.diagnostics()

    def async_smoke_diagnostics(self):
        runner=self.model_runner;model=runner.get_model();execution=model._residency_execution
        execution.cache.drain_transfers()
        account=execution.diagnostics()
        from .measurement import audit_accounting
        audit_accounting(account,execution.store.slot_bytes)
        experts=[p for n,p in model.named_parameters() if 'w13_weight' in n or 'w2_weight' in n]
        assert len(experts)==96 and all(p.device.type=='cpu' and p.is_pinned() for p in experts)
        assert execution.executed_layers==set(range(48)) and not execution.scheduler.active
        assert account['cache_capacity']==64 and account['cache_allocated_bytes']==64*9437184
        assert account['occupied_slots']<=64 and account['peak_occupancy']<=64
        if account['async_lifecycle'] is not None:
            state=account['async_lifecycle'];c=state['counts']
            assert state['pending']==0 and state['readers']==0 and state['retained_predecessors']==0
            assert c['submitted']==c['completed']
        return dict(execution=account,speculation=dict(runner._residency_spec_stats),
                    cpu_parameters=len(experts),gpu_expert_parameter_bytes=0)


def run(output):
    output.mkdir(parents=True,exist_ok=False)
    os.environ.update(VLLM_CPU_BACKED_EXPERTS='1',VLLM_CPU_EXPERT_CACHE_SLOTS='64',
        VLLM_CPU_EXPERT_CACHE_BYTES=str(64*9437184),VLLM_RESIDENCY_TRANSFER_MODE='sync',
        VLLM_RESIDENCY_PREFETCH_BUDGET='8',VLLM_RESIDENCY_PROPOSAL_IDENTITY='1',
        VLLM_RESIDENCY_GUIDED='0',VLLM_RESIDENCY_OBSERVE='0')
    from vllm import LLM,SamplingParams
    config=dict(method='eagle3',model='models/eagle3-draft',num_speculative_tokens=2,
                enable_adaptive_verification=False)
    llm=LLM(model='models/qwen3-target',dtype='bfloat16',enforce_eager=True,max_num_seqs=1,
        max_model_len=64,max_num_batched_tokens=64,gpu_memory_utilization=.5,async_scheduling=False,
        enable_prefix_caching=False,kernel_config={'moe_backend':'triton'},seed=2430,
        speculative_config=config,worker_extension_cls='residency.async_inference_smoke.AsyncSmokeWorker')
    reports={};pointers=None
    for transfer,mode in (('sync','demand'),('sync','guided'),('async','demand'),('async','guided')):
        setup=llm.llm_engine.collective_rpc('set_residency_comparison_mode',args=(mode,False))[0]
        if pointers is None:pointers=setup['pointers']
        assert pointers==setup['pointers']
        if transfer=='async' and mode=='demand':
            llm.llm_engine.collective_rpc('enable_async_transfers')
        response=llm.generate(['The capital of France is'],SamplingParams(
            temperature=0,max_tokens=12,seed=2430),use_tqdm=False)[0]
        generation=dict(text=response.outputs[0].text,token_ids=response.outputs[0].token_ids)
        label=transfer+'_'+mode
        (output/(label+'_generation.json')).write_text(json.dumps(generation,indent=2)+'\n')
        diagnostics=llm.llm_engine.collective_rpc('async_smoke_diagnostics')[0]
        assert generation['text'].strip() and diagnostics['execution']['transfer_mode']==transfer
        assert diagnostics['speculation']['verified_tokens']>0
        reports[label]=dict(generation=generation,diagnostics=diagnostics,setup=setup)
        (output/(label+'.json')).write_text(json.dumps(reports[label],indent=2)+'\n')
        if transfer=='async':
            reference=reports['sync_'+mode]
            assert generation['token_ids']==reference['generation']['token_ids']
            for counter in ('proposals','proposed_tokens','verifications','verified_tokens','accepted_tokens'):
                assert diagnostics['speculation'][counter]==reference['diagnostics']['speculation'][counter],counter
        print(label,'passed',flush=True)
    (output/'summary.json').write_text(json.dumps(dict(passed=True,cases=list(reports),
        slots=64,bytes=64*9437184,speculative_config=config,performance_claimed=False),indent=2)+'\n')
    llm.llm_engine.engine_core.shutdown()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    run(parser.parse_args().output_dir)
