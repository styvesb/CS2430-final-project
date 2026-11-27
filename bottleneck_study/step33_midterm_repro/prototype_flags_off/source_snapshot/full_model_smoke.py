"""Explicitly approved minimal demand-only full-model smoke; no benchmark."""
import argparse
import json
import os
from pathlib import Path


def inspect_worker(worker):
    import torch
    from vllm.model_executor.layers.fused_moe.cpu_backed import CPUBackedMoEMethod
    model = worker.model_runner.get_model()
    execution = model._residency_execution
    methods = [m.quant_method for m in model.modules()
               if isinstance(getattr(m,'quant_method',None),CPUBackedMoEMethod)]
    assert len(methods)==48 and all(m.cached_execution is execution for m in methods)
    experts = [p for n,p in model.named_parameters() if 'w13_weight' in n or 'w2_weight' in n]
    assert len(experts)==96 and all(p.device.type=='cpu' and p.is_pinned() for p in experts)
    assert execution.executed_layers==set(range(48))
    assert execution.store.allocated_bytes==75497472
    assert len(execution.cache.resident)<=8 and execution.cache.misses>0
    assert not execution.scheduler.active
    return {'layers_executed':sorted(execution.executed_layers),'expert_parameters_cpu':len(experts),
            'expert_gpu_bytes':sum(p.numel()*p.element_size() for p in experts if p.is_cuda),
            'cache_bytes':execution.store.allocated_bytes,'hits':execution.cache.hits,
            'misses':execution.cache.misses,'evictions':execution.cache.evictions,
            'gpu_allocated_bytes':torch.cuda.memory_allocated()}


class DiagnosticWorkerExtension:
    def get_residency_diagnostics(self):
        return inspect_worker(self)


def run(checkpoint, output):
    output.mkdir(parents=True,exist_ok=False)
    os.environ['VLLM_CPU_BACKED_EXPERTS']='1'
    os.environ['VLLM_CPU_EXPERT_CACHE_BYTES']='75497472'
    from vllm import LLM, SamplingParams
    llm=LLM(model=str(checkpoint),dtype='bfloat16',enforce_eager=True,
            max_num_seqs=1,max_model_len=64,max_num_batched_tokens=64,
            gpu_memory_utilization=.5,kernel_config={'moe_backend':'triton'},seed=2430,
            worker_extension_cls='residency.full_model_smoke.DiagnosticWorkerExtension')
    prompt='The capital of France is'
    response=llm.generate([prompt],SamplingParams(temperature=0,max_tokens=2),use_tqdm=False)[0]
    assert response.outputs[0].token_ids and response.outputs[0].text.strip()
    partial={'prompt':prompt,'token_ids':response.outputs[0].token_ids,'text':response.outputs[0].text}
    (output/'generation.json').write_text(json.dumps(partial,indent=2)+'\n')
    diagnostics=llm.llm_engine.collective_rpc('get_residency_diagnostics')
    report={'prompt':prompt,'token_ids':response.outputs[0].token_ids,
            'text':response.outputs[0].text,'diagnostics':diagnostics,
            'full_model_equivalence_claimed':False}
    (output/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=Path('models/qwen3-target'))
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    run(args.checkpoint,args.output_dir)
