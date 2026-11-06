"""One-request debug runner. Running this module with real models requires GPU approval."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess


class TraceWorker:
    def finish_execution_trace(self):
        import torch
        from . import execution_trace as xt
        execution=self.model_runner.get_model()._residency_execution
        if xt._sink is not None:
            xt.cache_snapshot(execution.cache, 'request.final.before_postprocessing')
            observer=getattr(self.model_runner._proposal_tracker(), 'observer', None)
            if observer is not None and observer.mailbox.pending is not None:
                xt.emit('prediction.unused', __name__, proposal_id=xt.proposal_key(observer.mailbox.pending[0]),
                    payload={'reason':'request finished before prediction consumed'})
            xt.emit('run.worker_metadata', __name__, payload={'gpu':torch.cuda.get_device_name(),
                'cuda_version':torch.version.cuda, 'cache_capacity':execution.store.capacity,
                'cache_payload_bytes':execution.store.allocated_bytes, 'static_routed_experts':[],
                'lookahead':execution.scheduler.lookahead, 'prefetch_budget':execution.prefetch_budget,
                'transfer_mode':execution.transfer_mode, 'eviction_policy':execution.scheduler.eviction_policy})
            xt.resolve_gpu()
            xt.resolve_deep()
            return xt.flush()


def preserve_failure(xt, error):
    """Attempt cleanup once, preserving the original exception and failed staging."""
    if xt._sink is None or xt._sink.finalizing:
        return
    try:
        xt.emit('request.error', __name__, payload={'error_type':type(error).__name__, 'incomplete':True})
        xt.flush()
    except BaseException as cleanup:
        error.add_note(f'Trace cleanup failed: {type(cleanup).__name__}: {cleanup}')


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target',default='models/qwen3-target')
    p.add_argument('--draft',default='models/eagle3-draft')
    p.add_argument('--predictor',default='experiments/residency_ridge_alpha10000_v1/draft_ridge.npz')
    p.add_argument('--prompt',default='The capital of France is')
    p.add_argument('--request-id',default='vpr-debug-001')
    p.add_argument('--max-new-tokens',type=int,default=8)
    p.add_argument('--gamma',type=int,choices=[2],default=2)
    p.add_argument('--cache-slots',type=int,choices=[64],default=64)
    p.add_argument('--transfer-mode',choices=['sync','async'],default='async')
    p.add_argument('--mode',choices=['demand','guided'],default='guided')
    p.add_argument('--max-events',type=int,default=500000)
    p.add_argument('--max-trace-mib',type=int,default=2048)
    p.add_argument('--record-text',action='store_true')
    p.add_argument('--deep',action='store_true')
    p.add_argument('--output-root',type=Path,default=Path('experiments/execution_traces'))
    return p


def run(args):
    if args.gamma!=2 or args.cache_slots!=64 or not 1<=args.max_new_tokens<=32:
        raise ValueError('Supported debug scope: gamma=2, slots=64, output 1..32 tokens')
    if not 2<=args.max_events<=1000000 or not 4<=args.max_trace_mib<=4096:
        raise ValueError('Trace caps: 2..1000000 events; 4..4096 MiB per producer')
    if os.getenv('VPR_TRACE_EXECUTION','0')!='1':
        raise ValueError('Explicit VPR_TRACE_EXECUTION=1 is required for this debug runner')
    for key in ('VLLM_RESIDENCY_ORACLE_RECORD','VLLM_RESIDENCY_ORACLE_REPLAY'):
        if os.getenv(key): raise ValueError('Debug runner requires Ridge, not Oracle configuration')
    if os.getenv('VLLM_RESIDENCY_EVICTION_POLICY','default')!='default':
        raise ValueError('Debug runner requires the default eviction policy')
    output=args.output_root / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    output.mkdir(parents=True,exist_ok=False)
    # Per-producer bounds, with at most four processes supported by this single-GPU runner.
    os.environ.update(VPR_TRACE_DIRECTORY=str(output.resolve()),VPR_TRACE_REQUEST_ID=args.request_id,
        VPR_TRACE_RECORD_TEXT=str(int(args.record_text)),VPR_TRACE_DEEP=str(int(args.deep)),
        VPR_TRACE_MAX_EVENTS=str(args.max_events),VPR_TRACE_MAX_BYTES=str(args.max_trace_mib*1024**2),
        VPR_TRACE_MAX_PASSES='16',VLLM_CPU_BACKED_EXPERTS='1',VLLM_CPU_EXPERT_CACHE_SLOTS='64',
        VLLM_CPU_EXPERT_CACHE_BYTES=str(64*9437184),VLLM_RESIDENCY_TRANSFER_MODE=args.transfer_mode,
        VLLM_RESIDENCY_PREFETCH_BUDGET='8',VLLM_RESIDENCY_PROPOSAL_IDENTITY='1',
        VLLM_RESIDENCY_GUIDED=str(int(args.mode=='guided')),VLLM_RESIDENCY_OBSERVE='0',
        VLLM_RESIDENCY_RIDGE_ARTIFACT=args.predictor,VLLM_RESIDENCY_ASYNC_METRICS='0')
    from . import execution_trace as xt
    from .trace_report import finalize
    from vllm import LLM, SamplingParams
    llm=None
    try:
        llm=LLM(model=args.target,dtype='bfloat16',enforce_eager=True,max_num_seqs=1,
            max_model_len=96,max_num_batched_tokens=96,gpu_memory_utilization=.5,
            async_scheduling=False,enable_prefix_caching=False,kernel_config={'moe_backend':'triton'},
            seed=2430,speculative_config=dict(method='eagle3',model=args.draft,
                num_speculative_tokens=2,enable_adaptive_verification=False),
            worker_extension_cls='residency.execution_trace_runner.TraceWorker')
        xt.select(args.request_id)
        commits={key:subprocess.check_output(command,text=True).strip() for key,command in {
            'project_commit':['git','rev-parse','HEAD'], 'fork_commit':['git','-C','runtime/vllm','rev-parse','HEAD'],
            'project_status':['git','status','--short'], 'fork_status':['git','-C','runtime/vllm','status','--short']}.items()}
        import hashlib
        from .observation import ARTIFACT_SHA256
        metadata=dict(**commits,target=args.target,draft=args.draft,predictor=args.predictor,
            predictor_sha256=hashlib.sha256(Path(args.predictor).read_bytes()).hexdigest(),
            expected_predictor_sha256=ARTIFACT_SHA256,predictor_config='float16 rounding; float32 StandardScaler; Ridge alpha10000; 4096→6144',
            gamma=2,cache_slots=64,max_new_tokens=args.max_new_tokens,seed=2430,temperature=0,
            prompt=args.prompt if args.record_text else '[redacted]',
            tracing_flags={k:v for k,v in os.environ.items() if k.startswith('VPR_TRACE_')},
            mode=args.mode,transfer_mode=args.transfer_mode,deep_perturbation=args.deep,
            startup_excluded=True,initial_residency='observed; no trace-induced cold reset')
        xt.emit('run.metadata',__name__,payload=metadata)
        xt.emit('request.submitted',__name__)
        engine=llm.llm_engine
        # Use the normal engine raw-input path with an explicit external request ID.
        engine.add_request(args.request_id,args.prompt,SamplingParams(
            temperature=0,max_tokens=args.max_new_tokens,seed=2430))
        final=None
        while engine.has_unfinished_requests():
            for response in engine.step():
                if response.finished: final=response
        if final is None: raise RuntimeError('Request completed without output')
        ids=list(final.outputs[0].token_ids)
        xt.emit('request.completed',__name__,payload={'token_ids':ids,
            'text':final.outputs[0].text if args.record_text else '[redacted]'})
        engine.collective_rpc('finish_execution_trace')
        xt.flush()
        tokenizer=llm.get_tokenizer()
        _,issues=finalize(output,lambda token:tokenizer.decode([token],skip_special_tokens=False) if args.record_text else '[redacted]')
        print(json.dumps({'output_directory':str(output),'tokens':len(ids),'validation':issues},indent=2))
    except BaseException as error:
        preserve_failure(xt, error)
        raise
    finally:
        if llm is not None: llm.llm_engine.engine_core.shutdown()


if __name__=='__main__':
    run(parser().parse_args())
