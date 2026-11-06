import json,os,time,resource,traceback
from pathlib import Path
os.environ.update(VPR_TRACE_EXECUTION='0',VLLM_CPU_BACKED_EXPERTS='1',VLLM_CPU_EXPERT_CACHE_SLOTS='8',VLLM_CPU_EXPERT_CACHE_BYTES=str(8*9437184),VLLM_RESIDENCY_TRANSFER_MODE='async',VLLM_RESIDENCY_ASYNC_METRICS='0',VLLM_RESIDENCY_PREFETCH_BUDGET='8',VLLM_RESIDENCY_PROPOSAL_IDENTITY='1',VLLM_RESIDENCY_GUIDED='0',VLLM_RESIDENCY_OBSERVE='0',VLLM_RESIDENCY_EVICTION_POLICY='default')
from vllm import LLM,SamplingParams
from vllm.sampling_params import RequestOutputKind
from residency.performance_eval import request
t=time.time(); out=Path(os.environ['VPR_SMOKE_OUT']); out.mkdir(parents=True,exist_ok=True)
if any((out/n).exists() for n in ('result.json','failure.json','exit_code')):
 raise RuntimeError(f'output already contains results: {out}')
try:
 llm=LLM(model='models/qwen3-target',dtype='bfloat16',enforce_eager=True,max_num_seqs=1,max_model_len=512,max_num_batched_tokens=512,gpu_memory_utilization=.5,async_scheduling=False,enable_prefix_caching=False,kernel_config={'moe_backend':'triton'},seed=2430,speculative_config=dict(method='eagle3',model='models/eagle3-draft',num_speculative_tokens=2,enable_adaptive_verification=False),worker_extension_cls='residency.system_benchmark.SystemWorker')
 init=time.time()-t
 p=SamplingParams(temperature=0,max_tokens=24,ignore_eos=True,seed=2430,output_kind=RequestOutputKind.CUMULATIVE)
 r,timing=request(llm,'Explain why cache residency matters for sparse expert models.',p)
 (out/'result.json').write_text(json.dumps({'ok':True,'init_seconds':init,'request_latency_ms':timing.get('request_latency_ms'),'output_tokens':len(r.outputs[0].token_ids),'peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024},indent=2))
 llm.llm_engine.engine_core.shutdown()
except BaseException:
 (out/'failure.json').write_text(traceback.format_exc()); raise
