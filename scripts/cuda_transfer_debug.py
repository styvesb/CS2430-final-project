"""One-shot CUDA diagnostics. A-D import no residency runtime; E alone uses it.

All cases run in separate child processes. No inference or performance benchmark.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


class Trace:
    def __init__(self,path,limit=512):
        self.events=[]
        self.limit=limit
        self.dropped=0
        self.path=Path(path)

    def __call__(self,event):
        if len(self.events)>=self.limit:
            self.dropped+=1
            return
        self.events.append(event)
        with self.path.open('a') as output:
            output.write(json.dumps(event)+'\n')

    def call(self,name,operation):
        start=time.perf_counter_ns()
        self(dict(operation=name,phase='start',timestamp_ns=start))
        try:
            return operation()
        finally:
            end=time.perf_counter_ns()
            self(dict(operation=name,phase='end',timestamp_ns=end,duration_ns=end-start))


def gate_module():
    spec=importlib.util.spec_from_file_location('standalone_test_gate',ROOT/'residency/cuda_test_gate.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_case(case,output,library):
    import torch
    output.mkdir(exist_ok=False)
    trace=Trace(output/'operations.jsonl')
    report=dict(case=case,torch=torch.__version__,errors=[],configuration=dict(
        CUDA_LAUNCH_BLOCKING=os.getenv('CUDA_LAUNCH_BLOCKING'),
        shapes=[[128,64],[64,64]],dtype='bfloat16',gate_timeout_ms=3000))
    gate=None
    backend=None
    try:
        report['gpu']=torch.cuda.get_device_name()
        cpu=(torch.ones((128,64),dtype=torch.bfloat16,pin_memory=True),
             torch.full((64,64),2,dtype=torch.bfloat16,pin_memory=True))
        buffers=tuple(torch.empty_like(t,device='cuda') for t in cpu)
        stream=torch.cuda.Stream()
        # Warm exactly the view/copy/stream/event code before the diagnostic.
        with torch.cuda.stream(stream):
            for dst,src in zip(buffers,cpu):dst.copy_(src,non_blocking=True)
            torch.cuda._sleep(1)
            warm=torch.cuda.Event(enable_timing=True);warm.record(stream)
        stream.synchronize()
        begin=torch.cuda.Event(enable_timing=True)
        end=torch.cuda.Event(enable_timing=True)
        is_backend=case.startswith('E')
        if is_backend:
            sys.path.insert(0,str(ROOT))
            from residency.cache import TorchExpertStore
            from residency.transfer_lifecycle import Attribution
            store=TorchExpertStore({(0,0):cpu},24576,device='cuda')
            backend=store.open_transfer_backend('async',debug_trace=trace)
            stream=backend.transfer_stream
            buffers=tuple(b[0] for b in store.buffers)
        trace.call('setup.begin_event.record',lambda:begin.record(stream))
        stream.synchronize()  # setup only, before any outstanding work
        if case in ('C','D','E_gate'):
            gm=gate_module()
            gate=gm.HostGate(library,timeout_ms=3000)
            trace.call('setup.gate.arm',lambda:gate.arm(stream))
        elif case in ('B','E_gpu'):
            with torch.cuda.stream(stream):
                trace.call('setup.ordinary_gpu_work',lambda:torch.cuda._sleep(1_000_000_000))
        # No synchronization occurs until submission and initial query are measured.
        start=time.perf_counter_ns()
        if is_backend:
            handle=backend.load((0,0),'speculative',Attribution('debug',1,1))
            ready=backend.lifecycle._slot(handle).event
            pending=trace.call('initial.event.query',lambda:not ready.query())
            trace.call('end_interval.event.record',lambda:end.record(stream))
        else:
            context=torch.cuda.stream(stream)
            trace.call('stream.context.enter',context.__enter__)
            try:
                # C isolates only event construction/record and stream management.
                if case!='C':
                    for i,(dst,src) in enumerate(zip(buffers,cpu),1):
                        trace.call(f'projection{i}.copy',lambda:dst.copy_(src,non_blocking=True))
                ready=trace.call('event.construct',lambda:torch.cuda.Event())
                trace.call('event.record_lazy_allocation',lambda:ready.record(stream))
                pending=trace.call('initial.event.query',lambda:not ready.query())
                trace.call('end_interval.event.record',lambda:end.record(stream))
            finally:
                trace.call('stream.context.exit',lambda:context.__exit__(None,None,None))
        report['host_submission_and_query_ns']=time.perf_counter_ns()-start
        report['initial_event_pending']=pending
        report['gate_expired_before_release']=gate.expired if gate else None
        if gate:
            trace.call('gate.release',gate.release)
        start_wait=time.perf_counter_ns()
        deadline=time.monotonic()+10
        while not trace.call('completion.event.query',ready.query):
            if time.monotonic()>deadline:raise TimeoutError('Completion query deadline')
            time.sleep(.01)
        report['host_completion_wait_ns']=time.perf_counter_ns()-start_wait
        trace.call('boundary.stream.synchronize',stream.synchronize)
        report['gpu_interval_including_artificial_work_ms']=begin.elapsed_time(end)
        if case!='C':
            report['exact_values']=all(torch.equal(b.cpu(),s) for b,s in zip(buffers,cpu))
        report['runtime_imported']=any(k.startswith('residency') for k in sys.modules)
        if not is_backend:assert not report['runtime_imported']
        report['completed']=True
    except Exception as error:
        report['errors'].append(repr(error));report['completed']=False
    finally:
        if gate:
            trace.call('cleanup.gate.close',gate.close)
        if backend and not backend.poisoned:
            trace.call('cleanup.backend.drain',backend.drain)
        report['operations']=trace.events
        report['trace_dropped']=trace.dropped
        (output/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--case',choices=('A','B','C','D','E_gpu','E_gate'))
    parser.add_argument('--library',type=Path)
    args=parser.parse_args()
    if args.case:
        run_case(args.case,args.output_dir,args.library)
        return
    args.output_dir.mkdir(parents=True,exist_ok=False)
    library=gate_module().build_gate(args.output_dir/'gate.so').resolve()
    results={}
    for case in ('A','B','C','D','E_gpu','E_gate'):
        folder=args.output_dir/case
        command=[sys.executable,str(Path(__file__).resolve()),'--case',case,
                 '--output-dir',str(folder),'--library',str(library)]
        with (args.output_dir/(case+'.log')).open('w') as log:
            try:
                process=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=30)
                results[case]=dict(exit_code=process.returncode)
            except subprocess.TimeoutExpired:
                results[case]=dict(timeout=True)
        result=folder/'results.json'
        if result.exists():results[case]['report']=json.loads(result.read_text())
        (args.output_dir/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
        print(case,json.dumps({k:v for k,v in results[case].items() if k!='report'}),flush=True)
    print('All cases attempted exactly once; no retries',flush=True)


if __name__=='__main__':main()
