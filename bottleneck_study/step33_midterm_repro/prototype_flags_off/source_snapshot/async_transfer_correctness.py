"""Independent isolated CUDA correctness cases; concurrency observations are diagnostic."""
import argparse
from contextlib import contextmanager
from collections import deque
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
import weakref
from unittest.mock import patch

import torch

from .cache import TorchExpertStore
from .transfer_lifecycle import Attribution, LifecycleError, State, StaleLoad, WouldBlock


def must_raise(error, fn):
    try:
        fn()
    except error:
        return
    raise AssertionError(f'Expected {error.__name__}')


def wait(event, seconds=10):
    deadline=time.monotonic()+seconds
    while not event.query():
        if time.monotonic()>deadline:raise TimeoutError('GPU event completion deadline')
        time.sleep(.001)


def audit(backend):
    s=backend.poll();c=s['counts']
    assert c.get('submitted',0)==c.get('completed',0)+c.get('failed',0)+s['pending']
    assert c.get('reserved',0)==(c.get('completed',0)+c.get('failed',0)
        +c.get('canceled_before_submit',0)+s['pending']+s['unsubmitted'])
    assert c.get('acquired',0)==c.get('readers_completed',0)+s['readers']
    assert s['occupied']<=backend.store.capacity
    assert s['metadata_records']<=2*backend.store.capacity
    assert s['readers']<=backend.lifecycle.max_readers
    return s


def fixture():
    cpu={(0,i):(torch.full((128,64),i+1,dtype=torch.bfloat16,pin_memory=True),
                 torch.full((64,64),i+11,dtype=torch.bfloat16,pin_memory=True)) for i in range(3)}
    slot_bytes=sum(t.numel()*t.element_size() for t in cpu[0,0])
    store=TorchExpertStore(cpu,slot_bytes,device='cuda')
    assert all(a.data_ptr()==b.data_ptr() for key in cpu for a,b in zip(cpu[key],store.weights[key]))
    backend=store.open_transfer_backend('async')
    with torch.cuda.stream(backend.transfer_stream):
        for b,s in zip(store.buffers,store.weights[0,0]):b[0].copy_(s,non_blocking=True)
        torch.cuda._sleep(1)
        event=torch.cuda.Event();event.record(backend.transfer_stream)
    event.synchronize()
    return store,backend


@contextmanager
def no_device_fence(store):
    with patch.object(store,'synchronize',side_effect=AssertionError('Device fence')), patch(
            'torch.cuda.synchronize',side_effect=AssertionError('Device-wide fence')):
        yield


@contextmanager
def defer_reaping(backend):
    """Keep conservative LOADING/RETIRING metadata independent of GPU speed.

    Only CPU polling is deferred; real CUDA events, waits, writes, and readers
    execute normally. Nothing is marked READY early. This deterministically
    exercises pending/retiring branches even when hardware finishes immediately.
    CPU tests separately verify real poll transitions with manually ordered events.
    """
    with patch.object(backend.lifecycle,'poll',return_value=None):
        yield


def outputs_for(store):
    return [torch.empty_like(b[0]) for b in store.buffers]


def read_expert(backend,handle,outputs):
    reader=backend.acquire(handle)
    for output,buffer in zip(outputs,backend.store.buffers):output.copy_(buffer[handle.slot])
    backend.release(handle,reader)
    return backend.lifecycle._slot(handle).readers[reader]


def exact(outputs,sources):
    assert all(torch.equal(out.cpu(),source) for out,source in zip(outputs,sources))


@torch.inference_mode()
def equality():
    store,backend=fixture();outputs=outputs_for(store)
    pointers=[b.data_ptr() for b in store.buffers]
    allocated=torch.cuda.memory_allocated()
    with no_device_fence(store):
        h=backend.load((0,0),'mandatory',Attribution('equality',1,1))
        assert torch.cuda.memory_allocated()==allocated
        ready=backend.lifecycle._slot(h).event
        assert ready.recorded
        wait(ready)
        done=read_expert(backend,h,outputs);wait(done)
        exact(outputs,store.weights[h.key]);snapshot=audit(backend)
    assert pointers==[b.data_ptr() for b in store.buffers]
    backend.drain()
    return dict(passed=True,exact_equal=True,max_absolute_difference=0,projections=2,
                stable_pointers=True,no_load_tensor_allocation=True,diagnostics=snapshot)


@torch.inference_mode()
def consumer_readiness():
    store,backend=fixture();outputs=outputs_for(store)
    trace=deque(maxlen=256);backend.debug_trace=trace.append
    first_done=torch.cuda.Event(enable_timing=True)
    both_done=torch.cuda.Event(enable_timing=True)
    consumer_start=torch.cuda.Event(enable_timing=True)
    copy=backend._copy_tensor;calls=0
    def checked(destination,source):
        nonlocal calls
        copy(destination,source);calls+=1
        if calls==1:first_done.record(backend.transfer_stream)
        if calls==2:both_done.record(backend.transfer_stream)
    with no_device_fence(store),defer_reaping(backend):
        with patch.object(backend,'_copy_tensor',side_effect=checked):
            h=backend.load((0,1),'speculative',Attribution('readiness',1,1))
        ready=backend.lifecycle._slot(h).event
        assert ready.recorded and ready.handle is h and calls==2
        r=backend.acquire(h)  # Always exercises actual wait even on fast hardware.
        consumer_start.record(backend.compute_stream)
        for out,b in zip(outputs,store.buffers):out.copy_(b[h.slot])
        backend.release(h,r)
        done=backend.lifecycle._slot(h).readers[r]
        assert backend.lifecycle.state(h)==State.LOADING
    wait(done)
    exact(outputs,store.weights[h.key])
    assert first_done.elapsed_time(both_done)>=0
    assert both_done.elapsed_time(consumer_start)>=0
    assert any(e['operation']=='compute.wait_ready' for e in trace)
    snapshot=audit(backend);backend.drain()
    return dict(passed=True,exact_equal=True,ready_wait_exercised=True,
                ready_follows_both_projections=True,diagnostics=snapshot)


@torch.inference_mode()
def demand_join():
    store,backend=fixture();outputs=outputs_for(store)
    with no_device_fence(store),defer_reaping(backend):
        h=backend.load((0,0),'speculative',Attribution('join',1,1))
        completion=backend.lifecycle._slot(h).event
        physically_pending=not completion.query()
        assert backend.demand(h.key) is h
        assert backend.load(h.key,'mandatory',Attribution('join',1,1)) is h
        assert backend.lifecycle._slot(h).event is completion
        assert backend.lifecycle.counts['submitted']==1
        assert backend.lifecycle.counts['in_flight_hits']==1 and h.origin=='speculative'
        done=read_expert(backend,h,outputs)
    wait(done);exact(outputs,store.weights[h.key])
    snapshot=audit(backend);backend.drain()
    return dict(passed=True,logical_loading_join=True,physically_pending_observed=physically_pending,
                original_origin_preserved=True,exact_equal=True,diagnostics=snapshot)


@torch.inference_mode()
def reader_lifetime():
    store,backend=fixture();old_values=outputs_for(store);new_values=outputs_for(store)
    owner=Attribution('reader',1,1)
    h=backend.load((0,0),'speculative',owner);backend.drain('warm')
    trace=deque(maxlen=256);backend.debug_trace=trace.append
    pointers=[b.data_ptr() for b in store.buffers]
    read_end=torch.cuda.Event(enable_timing=True)
    write_begin=torch.cuda.Event(enable_timing=True)
    write_end=torch.cuda.Event(enable_timing=True)
    consumer_start=torch.cuda.Event(enable_timing=True)
    copies=0;copy=backend._copy_tensor
    def checked_copy(destination,source):
        nonlocal copies
        if copies==0:write_begin.record(backend.transfer_stream)
        copy(destination,source);copies+=1
        if copies==2:write_end.record(backend.transfer_stream)
    with no_device_fence(store),defer_reaping(backend):
        reader=backend.acquire(h)
        # Ordinary work widens the observation window, but has no pass threshold.
        torch.cuda._sleep(100_000_000)
        for out,b in zip(old_values,store.buffers):out.copy_(b[h.slot])
        read_end.record(backend.compute_stream);backend.release(h,reader)
        reader_done=backend.lifecycle._slot(h).readers[reader]
        backend.evict(h)
        must_raise(LifecycleError,lambda:backend.acquire(h))
        start=time.perf_counter_ns()
        with patch.object(backend,'_copy_tensor',side_effect=checked_copy):
            new=backend.load((0,1),'mandatory',owner,retiring=h)
        submission_ns=time.perf_counter_ns()-start
        old_reader_pending=not reader_done.query()
        assert new.slot==h.slot and new.generation>h.generation
        must_raise(StaleLoad,lambda:backend.acquire(h))
        reader2=backend.acquire(new)
        consumer_start.record(backend.compute_stream)
        for out,b in zip(new_values,store.buffers):out.copy_(b[new.slot])
        backend.release(new,reader2)
        done=backend.lifecycle._slot(new).readers[reader2]
        peak=backend.lifecycle.snapshot()
    wait(done)
    exact(old_values,store.weights[h.key]);exact(new_values,store.weights[new.key])
    gap_ms=read_end.elapsed_time(write_begin)
    assert gap_ms>=0,'B write precedes A read completion'
    assert write_end.elapsed_time(consumer_start)>=0
    snapshot=audit(backend)
    assert pointers==[b.data_ptr() for b in store.buffers]
    assert snapshot['retained_predecessors']==0
    assert peak['metadata_records']==2 and peak['occupied']==1
    waits=[e for e in trace if e['phase']=='end' and e['operation']=='transfer.wait_previous_reader_or_write']
    assert len(waits)==1,'Replacement did not enqueue the established reader wait'
    assert not any(e['operation'].endswith('.synchronize') for e in trace)
    backend.drain()
    return dict(passed=True,exact_A=True,exact_B=True,reader_end_to_write_begin_ms=gap_ms,
                submission_ns=submission_ns,old_reader_pending_at_return=old_reader_pending,
                two_generation_peak=peak,diagnostics=snapshot)


@torch.inference_mode()
def ordered_bounds():
    store,backend=fixture();outputs=outputs_for(store);owner=Attribution('bounds',1,1)
    a=backend.load((0,0),'mandatory',owner);backend.drain('warm')
    with no_device_fence(store),defer_reaping(backend):
        done=read_expert(backend,a,outputs)
        backend.evict(a)
        b=backend.load((0,1),'mandatory',owner,retiring=a)
        b_ready=backend.lifecycle._slot(b).event
        backend.evict(b)
        must_raise(WouldBlock,lambda:backend.load((0,2),'mandatory',owner,retiring=b))
        bounded=backend.lifecycle.snapshot()
        assert bounded['metadata_records']==2
        assert bounded['counts']['reserved']==2
    wait(done);wait(b_ready)
    exact(outputs,store.weights[a.key]);audit(backend)
    assert backend.lifecycle.snapshot()['occupied']==0
    c=backend.load((0,2),'mandatory',owner)
    done=read_expert(backend,c,outputs);wait(done)
    exact(outputs,store.weights[c.key])
    snapshot=audit(backend);backend.drain()
    return dict(passed=True,third_generation_backpressure=True,mandatory_progress=True,
                max_metadata_records=bounded['metadata_records'],diagnostics=snapshot)


@torch.inference_mode()
def stale_events():
    store,backend=fixture();outputs=outputs_for(store);owner=Attribution('stale',1,1)
    a=backend.load((0,0),'speculative',owner)
    old_event=backend.lifecycle._slot(a).event
    backend.drain('warm')
    with no_device_fence(store),defer_reaping(backend):
        backend.evict(a)
        b=backend.load((0,1),'mandatory',owner,retiring=a)
        before=backend.lifecycle.snapshot()
        assert old_event.query()
        must_raise(StaleLoad,lambda:backend.acquire(a))
        must_raise(StaleLoad,lambda:backend.lifecycle.submit(a,old_event))
        assert backend.lifecycle.snapshot()==before
        assert backend.lifecycle.state(b)==State.LOADING
        done=read_expert(backend,b,outputs)
    wait(done);exact(outputs,store.weights[b.key])
    snapshot=audit(backend);backend.drain()
    return dict(passed=True,old_event_does_not_mutate_successor=True,exact_equal=True,
                diagnostics=snapshot)
@torch.inference_mode()
def fail_closed():
    # Inject an enqueue exception after a real first-projection copy. Do not
    # deliberately corrupt the CUDA context or fabricate a completed event.
    cpu={(0,0):(torch.ones(128,dtype=torch.bfloat16,pin_memory=True),
                  torch.ones(64,dtype=torch.bfloat16,pin_memory=True))}
    store=TorchExpertStore(cpu,384,device='cuda')
    backend=store.open_transfer_backend('async')
    original=backend._copy_tensor
    calls=0
    def partial(destination,source):
        nonlocal calls
        calls+=1
        if calls==2:raise RuntimeError('injected second-projection enqueue failure')
        original(destination,source)
    with patch.object(backend,'_copy_tensor',side_effect=partial):
        must_raise(LifecycleError,lambda:backend.load((0,0),'mandatory',Attribution('error',1,1)))
    h=backend.lifecycle.resident[(0,0)]
    must_raise(LifecycleError,lambda:backend.acquire(h))
    must_raise(LifecycleError,lambda:backend.load((0,0),'mandatory',Attribution('error',1,2)))
    must_raise(LifecycleError,backend.poll)
    must_raise(LifecycleError,backend.drain)
    # Test-only safe drain after the simulated error; backend stays poisoned.
    backend.transfer_stream.synchronize();backend.compute_stream.synchronize()
    snapshot=backend.lifecycle.snapshot()
    assert snapshot['pending']==1 and snapshot['occupied']==1
    assert not backend.lifecycle._slot(h).event.recorded
    assert backend.poisoned is not None and backend.store is store
    return dict(passed=True,injected=True,first_projection_submitted=True,
                uncertain_load_retained=True,diagnostics=snapshot)


@torch.inference_mode()
def real(checkpoint):
    from .gpu_correctness import load_experts
    cpu,provenance=load_experts(checkpoint,count=8)
    slot_bytes=sum(t.numel()*t.element_size() for t in cpu[0,0])
    store=TorchExpertStore(cpu,8*slot_bytes,device='cuda')
    backend=store.open_transfer_backend('async')
    pointers=[b.data_ptr() for b in store.buffers]
    allocation=torch.cuda.memory_allocated(store.device)
    owner=Attribution('checkpoint',1,1)
    handles=[backend.load(key,'speculative',owner) for key in cpu]
    assert torch.cuda.memory_allocated(store.device)==allocation
    for h in handles:
        reader=backend.acquire(h)
        # CPU equality is a test-boundary wait, not a backend operation.
        actual=[b[h.slot].clone() for b in store.buffers]
        backend.release(h,reader)
        backend.compute_stream.synchronize()
        assert all(torch.equal(a.cpu(),s) for a,s in zip(actual,cpu[h.key]))
    assert pointers==[b.data_ptr() for b in store.buffers]
    diagnostics=audit(backend)
    backend.drain()
    return dict(experts=8,slot_bytes=slot_bytes,allocated_bytes=store.allocated_bytes,
        exact_equal=True,max_absolute_difference=0,diagnostics=diagnostics,weights=provenance)





@torch.inference_mode()
def cleanup():
    baseline=torch.cuda.memory_allocated()
    def epoch(iteration):
        store,backend=fixture();outputs=outputs_for(store)
        sources=[weakref.ref(t) for ts in store.weights.values() for t in ts]
        owner=Attribution('cleanup',iteration+1,1)
        h=backend.load((0,0),'mandatory',owner)
        backend.drain('warm');assert backend.demand(h.key) is h
        backend.drain('mode');assert backend.demand(h.key) is h
        backend.drain('cold');assert not backend.lifecycle.resident
        with torch.cuda.stream(backend.transfer_stream):torch.cuda._sleep(1_000_000)
        newer=backend.load((0,0),'speculative',Attribution('cleanup',iteration+1,2))
        assert newer.generation>h.generation
        backend.drain('abort');assert not backend.lifecycle.resident
        final=backend.load((0,1),'mandatory',Attribution('cleanup',iteration+2,1))
        r=backend.acquire(final)
        for out,b in zip(outputs,store.buffers):out.copy_(b[final.slot])
        must_raise(WouldBlock,backend.drain)  # Unreleased acquisition remains owned.
        backend.release(final,r)
        exact(outputs,store.weights[final.key])
        snapshot=backend.drain()
        assert snapshot['pending']==0 and snapshot['metadata_records']==0 and snapshot['closed']
        assert all(ref() is not None and ref().is_pinned() for ref in sources)
        return snapshot
    snapshots=[]
    for i in range(3):
        snapshots.append(epoch(i));gc.collect()
    assert torch.cuda.memory_allocated()==baseline
    return dict(passed=True,epochs=3,source_ownership=True,cold_warm_abort_mode_close=True,
                no_tensor_leak=True,diagnostics=snapshots)


@torch.inference_mode()
def stress():
    baseline=torch.cuda.memory_allocated()
    def epoch(iteration):
        store,backend=fixture();outputs=outputs_for(store)
        owner=Attribution('stress',iteration+1,1)
        pointers=[b.data_ptr() for b in store.buffers]
        h=backend.load((0,0),'mandatory',owner);backend.drain('warm')
        peak=0
        for step in range(12):
            with no_device_fence(store),defer_reaping(backend):
                done=read_expert(backend,h,outputs)
                backend.evict(h)
                new=backend.load((0,(step+1)%3),'mandatory',owner,retiring=h)
                ready=backend.lifecycle._slot(new).event
                peak=max(peak,backend.lifecycle.snapshot()['metadata_records'])
            wait(done);wait(ready)
            exact(outputs,store.weights[h.key])
            audit(backend)
            assert pointers==[b.data_ptr() for b in store.buffers]
            h=new
        final=backend.drain()
        assert final['pending']==0 and final['metadata_records']==0 and peak==2
        return final
    snapshots=[]
    for iteration in range(3):
        snapshots.append(epoch(iteration));gc.collect()
    assert torch.cuda.memory_allocated()==baseline
    return dict(passed=True,epochs=3,reuses=36,exact_equal=True,peak_metadata_records=2,
                fixed_capacity=1,no_tensor_leak=True,diagnostics=snapshots)


@torch.inference_mode()
def async_diagnostic():
    store,backend=fixture();outputs=outputs_for(store)
    marker=torch.ones(4,device=store.device)
    marker.add_(2)  # Warm exact independent kernel outside diagnostic interval.
    backend.compute_stream.synchronize()
    with torch.cuda.stream(backend.transfer_stream):torch.cuda._sleep(1_000_000_000)
    with no_device_fence(store):
        start=time.perf_counter_ns()
        h=backend.load((0,0),'speculative',Attribution('diagnostic',1,1))
        submission_ns=time.perf_counter_ns()-start
        ready=backend.lifecycle._slot(h).event
        assert ready.recorded
        pending=not ready.query()  # Observation, never a correctness prerequisite.
        marker.add_(2)
        independent=torch.cuda.Event();independent.record(backend.compute_stream)
        wait(independent)
        marker_correct=marker.cpu().tolist()==[5]*4
        assert marker_correct
        done=read_expert(backend,h,outputs);wait(done)
        exact(outputs,store.weights[h.key]);audit(backend)
    backend.drain()
    return dict(passed=True,diagnostic_only=True,
                concurrency_status='observed' if pending else 'inconclusive',
                initial_ready_pending=pending,submission_ns=submission_ns,
                independent_output_correct=marker_correct,no_device_fence=True,
                useful_compute_transfer_overlap_established=False)


CASES={
    'A_equality':equality,
    'B_consumer_readiness':consumer_readiness,
    'C_demand_join':demand_join,
    'D_reader_lifetime':reader_lifetime,
    'E_ordered_bounds':ordered_bounds,
    'F_stale_events':stale_events,
    'G_partial_failure':fail_closed,
    'H_cleanup':cleanup,
    'I_real_experts':real,
    'J_stress':stress,
    'async_diagnostic':async_diagnostic,
}


def child(case,output,checkpoint):
    output.mkdir(parents=True,exist_ok=False)
    report=dict(case=case,torch=torch.__version__,gpu=torch.cuda.get_device_name(),errors=[])
    try:
        result=CASES[case](checkpoint) if case=='I_real_experts' else CASES[case]()
        report.update(passed=True,result=result)
    except Exception as error:
        report.update(passed=False);report['errors'].append(repr(error))
        raise
    finally:
        (output/'results.json').write_text(json.dumps(report,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--case',choices=tuple(CASES))
    args=p.parse_args()
    if args.case:
        child(args.case,args.output_dir,args.checkpoint)
        return
    args.output_dir.mkdir(parents=True,exist_ok=False)
    summary=dict(passed=False,cases={},failed_cases=[])
    path=args.output_dir/'summary.json'
    for case in CASES:
        command=[sys.executable,'-m','residency.async_transfer_correctness','--case',case,
                 '--checkpoint',str(args.checkpoint),'--output-dir',str(args.output_dir/case)]
        with (args.output_dir/(case+'.log')).open('w') as log:
            try:
                completed=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=45)
                entry=dict(exit_code=completed.returncode)
            except subprocess.TimeoutExpired:
                entry=dict(timeout=True)
        result=args.output_dir/case/'results.json'
        if result.exists():entry['report']=json.loads(result.read_text())
        summary['cases'][case]=entry
        passed=entry.get('exit_code')==0 and entry.get('report',{}).get('passed',False)
        if not passed:summary['failed_cases'].append(case)
        path.write_text(json.dumps(summary,indent=2)+'\n')
        print(case,'passed' if passed else 'FAILED (continuing in fresh process)',flush=True)
    summary['passed']=not summary['failed_cases']
    path.write_text(json.dumps(summary,indent=2)+'\n')
    if summary['failed_cases']:raise SystemExit(1)
    print('All independent correctness cases passed; no inference or benchmark',flush=True)


if __name__=='__main__':main()
