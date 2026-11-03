"""Approval-required EAGLE-3 demand-only smoke; no predictor is loaded."""
import argparse
import json
import os
from pathlib import Path
from .full_model_smoke import inspect_worker


class EagleDiagnostics:
    def get_eagle_residency_diagnostics(self):
        from vllm.model_executor.layers.fused_moe.cpu_backed import CPUBackedMoEMethod
        from vllm.v1.worker.gpu.spec_decode.eagle.speculator import EagleSpeculator
        runner=self.model_runner
        assert isinstance(runner.speculator,EagleSpeculator)
        draft=runner.speculator.model
        assert not any(isinstance(getattr(m,'quant_method',None),CPUBackedMoEMethod) for m in draft.modules())
        assert not hasattr(draft,'_residency_execution')
        result=inspect_worker(self)
        result['speculation']=dict(runner._residency_spec_stats)
        result['alignment']=runner._residency_proposals.events
        assert result['speculation']['proposals'] > 0
        assert result['speculation']['verified_tokens'] > 0
        result['alignment_matched'] = sum(e['matched'] for e in result['alignment'])
        execution=runner.get_model()._residency_execution
        assert execution.scheduler.predicted_per_layer == (8 if execution.guided else 0)
        result['execution']=execution.diagnostics()
        tracker=runner._residency_proposals
        if hasattr(tracker,'observer'):
            result['observation']=tracker.observer.diagnostics()
        return result


def run(checkpoint,draft,output,observe=False):
    output.mkdir(parents=True,exist_ok=False)
    os.environ['VLLM_CPU_BACKED_EXPERTS']='1'
    os.environ['VLLM_CPU_EXPERT_CACHE_BYTES']='75497472'
    os.environ['VLLM_RESIDENCY_PROPOSAL_IDENTITY']='1'
    if observe:
        os.environ['VLLM_RESIDENCY_OBSERVE']='1'
    from vllm import LLM,SamplingParams
    config=dict(method='eagle3',model=str(draft),num_speculative_tokens=2,
                enable_adaptive_verification=False)
    llm=LLM(model=str(checkpoint),dtype='bfloat16',enforce_eager=True,max_num_seqs=1,
        max_model_len=64,max_num_batched_tokens=64,gpu_memory_utilization=.5,async_scheduling=False,
        kernel_config={'moe_backend':'triton'},seed=2430,speculative_config=config,
        worker_extension_cls='residency.eagle_smoke.EagleDiagnostics')
    prompt='The capital of France is'
    response=llm.generate([prompt],SamplingParams(temperature=0,max_tokens=12),use_tqdm=False)[0]
    generation=dict(prompt=prompt,text=response.outputs[0].text,token_ids=response.outputs[0].token_ids)
    (output/'generation.json').write_text(json.dumps(generation,indent=2)+'\n')
    assert generation['text'].strip() and generation['token_ids']
    diagnostics=llm.llm_engine.collective_rpc('get_eagle_residency_diagnostics')
    errors=[] if all(d['alignment_matched'] > 0 for d in diagnostics) else ['No verified proposal identity matched']
    if observe:
        for d in diagnostics:
            observation=d.get('observation',{})
            stats=observation.get('stats',{})
            if not (stats.get('predictions',0)>0 and stats.get('matching_verifications',0)==d['alignment_matched']
                    and observation.get('artifact_load_count')==1 and not observation.get('pending',True)):
                errors.append('Observation capture/prediction/lifecycle checks failed')
    (output/'results.json').write_text(json.dumps(dict(generation=generation,
        speculative_config=config,diagnostics=diagnostics,errors=errors),indent=2)+'\n')
    assert not errors, errors
    print(json.dumps(generation),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=Path('models/qwen3-target'))
    p.add_argument('--draft',type=Path,default=Path('models/eagle3-draft'))
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--observe',action='store_true')
    a=p.parse_args();run(a.checkpoint,a.draft,a.output_dir,a.observe)
