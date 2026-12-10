"""Supplemental early/late diagnostics after the event-state correction.

Never contributes headline timing. Reuses saved greedy demand references and
the same loaded-model configuration, checkpoints, global slots and scheduler.
"""
import argparse
import json
import os
from pathlib import Path
import time
import traceback

from .live_predictor_benchmark import LiveWorker,validate
from .system_benchmark import write,sha


def run(root):
    out=root/'readiness_recovery64';out.mkdir(exist_ok=False)
    manifest=json.loads((root/'manifest.json').read_text())
    references={}
    with (root/'slots64/requests.jsonl').open() as f:
        for line in f:
            row=json.loads(line)
            if row['policy']=='demand' and row['kind']=='correctness':references[row['prompt_id']]=row
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[key]='4'
    os.environ.update(VPR_TRACE_EXECUTION='0',VLLM_CPU_BACKED_EXPERTS='1',
        VLLM_CPU_EXPERT_CACHE_SLOTS='64',VLLM_CPU_EXPERT_CACHE_BYTES=str(64*9437184),
        VLLM_RESIDENCY_TRANSFER_MODE='async',VLLM_RESIDENCY_ASYNC_METRICS='0',
        VLLM_RESIDENCY_PREFETCH_BUDGET='8',VLLM_RESIDENCY_PROPOSAL_IDENTITY='1',
        VLLM_RESIDENCY_GUIDED='0',VLLM_RESIDENCY_OBSERVE='0',VLLM_RESIDENCY_EVICTION_POLICY='default')
    for key in ('VLLM_RESIDENCY_ORACLE_RECORD','VLLM_RESIDENCY_ORACLE_REPLAY','CS2430_TRACE_DIR'):os.environ.pop(key,None)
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
            worker_extension_cls='residency.live_predictor_benchmark.LiveWorker')
        write(out/'provenance.json',dict(source_sha256=sha(__file__),startup_seconds=time.time()-started,
            role='diagnostic only, no headline timings',references='slots64 demand correctness records'))
        params=SamplingParams(temperature=0,max_tokens=24,ignore_eos=True,seed=2430,output_kind=RequestOutputKind.CUMULATIVE)
        policies=('p1','p2','p2_p6')
        for index,prompt in enumerate(manifest['prompts']):
            offset=index%3
            for policy in policies[offset:]+policies[:offset]:
                setup=llm.llm_engine.collective_rpc('set_live_mode',args=(policy,manifest['artifacts'],True))[0]
                response,timing=request(llm,prompt['prompt'],params)
                row=dict(policy=policy,slots=64,prompt_id=prompt['id'],kind='correctness',repeat=-1,
                    diagnostic_recovery=True,setup=setup,timing=timing,
                    token_ids=response.outputs[0].token_ids,text=response.outputs[0].text)
                row['diagnostics']=llm.llm_engine.collective_rpc('live_diagnostics')[0]
                with (out/'requests.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                validate(row,references[prompt['id']])
                assert row['diagnostics']['audit']['readiness_instrumentation']=='state_or_event_v2'
                print('recovery64',policy,prompt['id'],'passed',flush=True)
        write(out/'complete.json',dict(passed=True,diagnostic_requests=30,headline_requests=0))
    except BaseException:
        write(out/'failure.json',dict(traceback=traceback.format_exc()));raise
    finally:
        if llm is not None:llm.llm_engine.engine_core.shutdown()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-dir',type=Path,required=True)
    run(parser.parse_args().output_dir)
