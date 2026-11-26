"""Isolated fixed-buffer transfer backend; never selected by live vLLM loading."""
from . import execution_trace as xt
import os
import threading
from contextlib import contextmanager
from time import perf_counter_ns

from .transfer_lifecycle import LifecycleError, TransferLifecycle, WouldBlock


def transfer_mode(mode=None):
    mode = os.getenv('VLLM_RESIDENCY_TRANSFER_MODE', 'sync') if mode is None else mode
    if mode not in ('sync', 'async'):
        raise ValueError('VLLM_RESIDENCY_TRANSFER_MODE must be sync or async')
    return mode


def open_transfer_backend(store, mode=None, *, debug_trace=None):
    """One exclusive backend per store. Environment is read only by this opt-in API."""
    mode = transfer_mode(mode)
    if getattr(store, '_isolated_transfer_backend', None) is not None:
        raise LifecycleError('Store already has an isolated transfer backend')
    backend = TransferBackend(store, mode, debug_trace=debug_trace)
    store._isolated_transfer_backend = backend
    return backend


class _CudaCompletion:
    error = None

    def __init__(self, backend, handle):
        import torch
        self.backend, self.handle = backend, handle
        self.event = backend._cuda(lambda: torch.cuda.Event(), 'event.construct')
        self.recorded = False

    def record(self, stream):
        self.backend._cuda(lambda: self.event.record(stream), 'event.record_lazy_allocation')
        self.recorded = True

    def query(self):
        return self.recorded and self.backend._cuda(self.event.query, 'event.query')


class _GroupCompletion(_CudaCompletion):
    """One compute-stream event shared by all readers of a demand group.

    Recorded after the group's kernel was enqueued, exactly where the per-reader
    events are recorded; completion is monotonic, so a true query is remembered.
    """
    def __init__(self, backend):
        super().__init__(backend, None)
        self.done = False

    def query(self):
        if not self.done:
            self.done = bool(super().query())
        return self.done


class TransferBackend:
    """Single CPU owner and one validated CUDA compute stream; no background worker.

    Caller must use this API exclusively while attached and retain immutable CPU
    weights. Access buffers only between acquire/release on the compute stream.
    At most one retiring predecessor per slot; additional reuse gets WouldBlock.
    """
    def __init__(self, store, mode, *, debug_trace=None):
        self.store, self.mode = store, mode
        self.debug_trace = debug_trace  # Optional bounded diagnostic sink; disabled by default.
        self.metrics = None
        self.owner_thread = threading.get_ident()
        self.poisoned = None
        self.lifecycle = TransferLifecycle(store.capacity, max_readers=2*store.capacity,
            page_slots=getattr(store, 'page_slots', None), page_of=getattr(store, 'page_of', None))
        self.compute_stream = self.transfer_stream = None
        # Opt-in: one stream check, one poll and one reader event per demand group
        # instead of per expert. Off by default; never used while tracing or metrics are on.
        self.group_fastpath = mode == 'async' and os.getenv('VPR_GROUP_FASTPATH', '0') == '1'
        if mode == 'async':
            import torch
            if store.device.type != 'cuda' or len(store.buffers) != 2:
                raise ValueError('Async backend requires two fixed CUDA expert buffers')
            if torch.cuda.device_count() != 1 or any(b.dtype != torch.bfloat16 for b in store.buffers):
                raise ValueError('Async backend supports one visible CUDA GPU and BF16 experts')
            if any(not t.is_pinned() or t.device.type != 'cpu'
                   or not t.is_contiguous() for ts in store.weights.values() for t in ts):
                raise ValueError('Async sources must be contiguous pinned CPU tensors')
            self.compute_stream = self._cuda(lambda: torch.cuda.current_stream(store.device), 'stream.current')
            self.transfer_stream = self._cuda(lambda: torch.cuda.Stream(device=store.device), 'stream.create')
            # Order allocation/initialization on the owner stream before side-stream writes.
            self._cuda(lambda: self.transfer_stream.wait_stream(self.compute_stream), 'stream.initial_wait')
            if os.getenv('VLLM_RESIDENCY_ASYNC_METRICS','0') == '1':
                from .async_metrics import AsyncMetrics
                self.metrics = AsyncMetrics(self)

    def _check(self):
        if threading.get_ident() != self.owner_thread:
            raise LifecycleError('Backend requires its creating CPU thread')
        if self.poisoned is not None:
            raise LifecycleError('CUDA backend poisoned; retain storage and terminate worker: '+self.poisoned)
        if self.mode == 'async':
            import torch
            current = self._cuda(lambda: torch.cuda.current_stream(self.store.device), 'stream.current')
            if current != self.compute_stream:
                raise LifecycleError('Only the creating compute stream is supported')
            if self._cuda(torch.cuda.is_current_stream_capturing, 'stream.capture_query'):
                raise LifecycleError('CUDA graphs are unsupported')

    def _traced(self, name, operation):
        if getattr(self,'profile_ranges',False) and (name.startswith('load') or name=='backend.load'):
            import torch
            original=operation
            def operation():
                with torch.profiler.record_function('vpr.'+name):return original()
        sink = self.debug_trace
        if sink is None and self.metrics is None and not xt.active():
            return operation()
        start = perf_counter_ns()
        if sink is not None:sink(dict(operation=name, phase='start', timestamp_ns=start))
        try:
            with xt.scope('backend.'+name, __name__):
                return operation()
        finally:
            end = perf_counter_ns()
            event=dict(operation=name, phase='end', timestamp_ns=end, duration_ns=end-start)
            if sink is not None:sink(event)
            if self.metrics is not None:self.metrics.host(event)

    @contextmanager
    def _context(self, name, context):
        self._traced(name+'.enter', context.__enter__)
        try:
            yield
        finally:
            self._traced(name+'.exit', lambda: context.__exit__(None, None, None))

    def _cuda(self, operation, name='cuda.operation'):
        try:
            start=self.metrics.before_wait() if self.metrics is not None and name=='compute.wait_ready' else None
            result=self._traced(name, operation)
            if self.metrics is not None and name=='compute.wait_ready':self.metrics.after_wait(start)
            return result
        except Exception as error:
            if self.metrics is not None and self.poisoned is None:self.metrics.counts['cuda_failures']+=1
            # Never advertise completion or discard ownership after uncertain CUDA work.
            self.poisoned = str(error)
            raise LifecycleError('CUDA operation failed; backend poisoned') from error

    def poll(self, *, snapshot=True):
        self._check()
        self.lifecycle.poll()
        # The snapshot scans every slot; hot paths pass snapshot=False.
        return self.lifecycle.snapshot() if snapshot else None

    def load(self, key, origin, attribution, *, victim=None, retiring=None):
        return self._traced('backend.load', lambda: self._load(key, origin, attribution, victim=victim, retiring=retiring))

    def _load(self, key, origin, attribution, *, victim=None, retiring=None):
        self._traced('backend.check', self._check)
        if key not in self.store.weights:
            raise KeyError(key)
        observation=self.metrics.start(duplicate=key in self.lifecycle.resident) if self.metrics is not None else None
        if retiring is not None:
            if victim is not None or self.mode != 'async':
                raise LifecycleError('Ordered reuse requires async mode and one explicit retiring handle')
            def order(dependencies):
                for completion in dependencies:
                    if (not isinstance(completion, _CudaCompletion) or completion.backend is not self
                            or (completion.handle is not retiring and not isinstance(completion, _GroupCompletion))
                            or not completion.recorded):
                        raise LifecycleError('Replacement dependency must be recorded for the retiring generation')
                    self._cuda(lambda: self.transfer_stream.wait_event(completion.event),
                               'transfer.wait_previous_reader_or_write')
            handle = self._traced('lifecycle.reserve_ordered', lambda: self.lifecycle.reserve_ordered(
                key, origin, attribution, retiring, order))
        else:
            handle = self._traced('lifecycle.reserve_poll', lambda: self.lifecycle.reserve(key, origin, attribution, victim=victim))
        slot = self._traced('lifecycle.slot_lookup', lambda: self.lifecycle._slot(handle))
        if slot.submitted:
            return handle  # Duplicate requests join the exact original transfer.
        if self.mode == 'sync':
            self.lifecycle.load_synchronously(self.store, handle)
            return handle
        if xt.active():
            xt.emit('transfer.enqueue', __name__, transfer_id=f'load{handle.load_id}', layer_id=key[0], expert_id=key[1], cache_slot_id=handle.slot, slot_generation=handle.generation, cuda_stream=str(self.transfer_stream.cuda_stream), device=str(self.store.device), measurement_kind='host_enqueue', payload={'reason':origin,'bytes':self.store.slot_bytes,'source':'pinned_cpu','destination':'fixed_gpu_slot','predecessor_load_id':retiring.load_id if retiring else None})
        completion = _CudaCompletion(self, handle)
        self._traced('lifecycle.submit', lambda: self.lifecycle.submit(handle, completion))
        if self.metrics is not None:self.metrics.submitted(handle,observation)
        import torch
        def enqueue():
            context = self._traced('stream.context_construct', lambda: torch.cuda.stream(self.transfer_stream))
            with self._context('stream.context', context), torch.no_grad():
                if self.metrics is not None:self.metrics.mark('copy_begin')
                timing=xt.gpu_start(f'load{handle.load_id}', 'transfer.copy', self.transfer_stream) if xt.active() else None
                for index, (destination, source) in enumerate(zip(self.store.buffers, self.store.weights[key])):
                    target = self._traced(f'projection{index+1}.view', lambda: destination[handle.slot])
                    self._traced(f'load{handle.load_id}.{handle.origin}.projection{index+1}.copy', lambda: self._copy_tensor(target, source))
                if self.metrics is not None:self.metrics.mark('copy_end')
                xt.gpu_end(timing)
                completion.record(self.transfer_stream)  # after BOTH projections
                if self.metrics is not None:self.metrics.end(completion)
        self._cuda(enqueue)
        return handle

    @staticmethod
    def _copy_tensor(destination, source):
        destination.copy_(source, non_blocking=True)

    def demand(self, key):
        self._check()
        handle=self.lifecycle.demand(key)
        if self.metrics is not None:
            from .transfer_lifecycle import State
            self.metrics.demand(handle,self.lifecycle.state(handle)==State.READY)
        return handle

    def acquire(self, handle):
        self._check()
        def dependency(completion):
            if completion.handle is not handle or not completion.recorded:
                raise LifecycleError('Unrecorded or mismatched transfer dependency')
            if xt.active(): xt.emit('transfer.wait_dependency', __name__, transfer_id=f'load{handle.load_id}', layer_id=handle.key[0], expert_id=handle.key[1], cache_slot_id=handle.slot, dependencies=[f'load{handle.load_id}/ready'], payload={'safe_on_compute_stream_after_wait':True})
            self._cuda(lambda: self.compute_stream.wait_event(completion.event), 'compute.wait_ready')
        return self.lifecycle.acquire(handle,
            establish_dependency=dependency if self.mode == 'async' else None)

    def fast_groups(self):
        return (self.group_fastpath and self.metrics is None and self.debug_trace is None
                and not xt.active())

    def acquire_group(self, keys):
        self._check()
        def dependency(handle, completion):
            if completion.handle is not handle or not completion.recorded:
                raise LifecycleError('Unrecorded or mismatched transfer dependency')
            self._cuda(lambda: self.compute_stream.wait_event(completion.event), 'compute.wait_ready')
        try:
            return self.lifecycle.acquire_group(keys, dependency)
        except WouldBlock as error:
            if "Reader metadata bound" not in str(error):
                raise
            # Back-pressure: with the asynchronous index copy the host can run ahead of the GPU, so reader
            # records of earlier groups are still pending. Let the compute stream finish them, reap, retry.
            # The bound check precedes any state change, so the retry starts from a clean state.
            self._cuda(lambda: self.compute_stream.synchronize(), "compute.synchronize")
            self.reader_backpressure_syncs = getattr(self, "reader_backpressure_syncs", 0) + 1
            return self.lifecycle.acquire_group(keys, dependency)

    def release_group(self, pairs):
        self._check()
        if pairs:
            event = _GroupCompletion(self)
            event.record(self.compute_stream)
            self.lifecycle.release_group(pairs, event)
        self.lifecycle.poll()

    def release(self, handle, reader):
        self._check()
        slot = self.lifecycle._slot(handle)
        if reader not in slot.readers or slot.readers[reader] is not None:
            raise LifecycleError('Unknown or already released reader')
        if self.mode == 'sync':
            from .transfer_lifecycle import ManualEvent
            self.store.synchronize()
            event = ManualEvent()
            event.complete()
        else:
            event = _CudaCompletion(self, handle)
            event.record(self.compute_stream)
        self.lifecycle.release(handle, reader, event)

    def evict(self, handle, *, reap=True):
        self._check()
        self.lifecycle.evict(handle, reap=reap)
        if self.metrics is not None:self.metrics.evict(handle)

    def make_reusable(self, handle, *, speculative=False):
        """Keep the selected victim; only bound-related predecessor work may wait."""
        self._check()
        self.lifecycle.poll()
        slot = self.lifecycle._slot(handle)
        if slot.predecessor is None:
            return
        if speculative:
            raise WouldBlock('Selected slot still retains its previous generation')
        previous = slot.predecessor
        events = list(previous.readers.values())
        if previous.submitted and not previous.settled:
            events.append(previous.event)
        for completion in events:
            if completion is None or not completion.recorded:
                raise LifecycleError('Mandatory progress requires established completions')
            with xt.scope('mandatory.predecessor_wait', __name__, layer_id=handle.key[0], expert_id=handle.key[1], cache_slot_id=handle.slot, transfer_id=f'load{handle.load_id}'):
                self._cuda(completion.event.synchronize, 'mandatory.predecessor_backpressure')
        self.lifecycle.poll()
        if self.lifecycle._slot(handle).predecessor is not None:
            raise LifecycleError('Predecessor failed to retire')

    def drain(self, operation='close'):
        """Conservative boundary drain; no normal load/acquire/release host waits."""
        self._check()
        if operation not in ('close', 'abort', 'cold', 'warm', 'mode'):
            raise ValueError('Unknown drain operation')
        if self.mode == 'async':
            self._cuda(self.transfer_stream.synchronize, 'transfer.synchronize')
            self._cuda(self.compute_stream.synchronize, 'compute.synchronize')
        if self.metrics is not None:
            if operation in ('cold','abort','close'):
                for handle in self.lifecycle.resident.values():self.metrics.evict(handle)
            self.metrics.collect()
        if operation in ('warm', 'cold'):
            done = self.lifecycle.reset(warm=operation == 'warm')
        else:
            done = getattr(self.lifecycle, {'mode': 'switch_mode'}.get(operation, operation))()
        if not done:
            raise WouldBlock('Drain needs owner to release outstanding acquisitions')
        return self.lifecycle.snapshot()
