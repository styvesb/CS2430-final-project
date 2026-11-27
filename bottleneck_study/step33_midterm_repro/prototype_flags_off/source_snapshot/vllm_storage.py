"""One shared GPU slot pool over the modified vLLM model's pinned CPU owners."""
from .cache import TorchExpertStore


def create_expert_store(model, budget_bytes=None):
    if hasattr(model, '_residency_expert_store'):
        raise RuntimeError('An expert store already exists for this model')
    from vllm.model_executor.layers.fused_moe.cpu_backed import expert_views
    import os
    import torch
    from .capacity import cache_allocation
    weights = expert_views(model)
    slots, allocated, _ = cache_allocation(weights, budget_bytes,
        os.getenv('VLLM_CPU_EXPERT_CACHE_SLOTS'))
    free, _ = torch.cuda.mem_get_info()
    if allocated + 1024**3 > free:
        raise RuntimeError('Insufficient free GPU memory for expert slots plus 1 GiB reserve')
    store = TorchExpertStore(weights, allocated, device='cuda')
    store.configured_capacity = slots
    if store.capacity != slots:
        raise RuntimeError('Expert cache allocation differs from configured capacity')
    model._residency_expert_store = store
    return store


class CachedExecution:
    """One demand-only scheduler/cache shared by all layers of one loaded model."""
    def __init__(self, model, budget_bytes=None):
        from .cache import ExpertCache
        from .scheduler import ResidencyScheduler
        self.store = create_expert_store(model, budget_bytes)
        layers = sorted({layer for layer, _ in self.store.weights})
        if layers != list(range(len(layers))):
            raise ValueError('Execution requires contiguous layers starting at zero')
        if self.store.capacity < 8:
            raise ValueError('Cache must hold at least eight experts')
        from .belady import eviction_policy
        policy = eviction_policy()
        if policy == 'belady':
            from .belady import validate_live_configuration
            validate_live_configuration(self.store.capacity,len(layers),8)
        from .cuda_transfer import transfer_mode
        self.transfer_mode = transfer_mode()
        backend = self.store.open_transfer_backend('async') if self.transfer_mode == 'async' else None
        self.cache = ExpertCache(self.store, transfer_backend=backend)
        self.scheduler = ResidencyScheduler(self.cache, layers=len(layers),
            predicted_per_layer=0, eviction_policy=policy)
        from .oracle import configured_trace
        self.oracle_trace = configured_trace()
        self.scheduler.oracle_trace = self.oracle_trace
        self.executed_layers = set()
        self.guided = False
        self.lifecycle = dict(guided_passes=0, demand_fallbacks=0, resets=0)
        self.fallback_reasons = {}
        import os
        raw_budget = os.getenv('VLLM_RESIDENCY_PREFETCH_BUDGET', '8')
        try:
            self.prefetch_budget = int(raw_budget)
        except ValueError:
            raise ValueError('VLLM_RESIDENCY_PREFETCH_BUDGET must be 0, 2, 4, 6 or 8') from None
        if self.prefetch_budget not in (0, 2, 4, 6, 8):
            raise ValueError('VLLM_RESIDENCY_PREFETCH_BUDGET must be 0, 2, 4, 6 or 8')
        if policy == 'belady' and self.prefetch_budget != 8:
            raise ValueError('Live Belady requires the unchanged K=8 budget')
        flag = os.getenv('VLLM_RESIDENCY_GUIDED', '0')
        if flag not in ('0','1'):
            raise ValueError('VLLM_RESIDENCY_GUIDED must be 0 or 1')
        self.configure_guidance(flag == '1')

    def configure_guidance(self, guided):
        if self.scheduler.active:
            raise RuntimeError('Cannot change mode during a pass')
        self.cache.drain_transfers()
        self.guided = guided
        self.scheduler.predicted_per_layer = self.prefetch_budget if guided else 0

    def begin_forward(self, scores=None, reason='missing_prediction'):
        if not self.guided:
            raise RuntimeError('Runner lifecycle is only for guided mode')
        if self.scheduler.active:
            self.abort_forward('unfinished_previous_pass')
            scores, reason = None, 'unfinished_previous_pass'
        if scores is not None:
            import numpy as np
            try:
                values = np.asarray(scores)
                valid = values.shape == (self.scheduler.layers,self.scheduler.experts) and np.isfinite(values).all()
            except (TypeError, ValueError):
                valid = False
            if not valid:
                scores, reason = None, 'invalid_prediction'
        self.scheduler.begin_pass(scores)
        if scores is None:
            self.lifecycle['demand_fallbacks'] += 1
            self.fallback_reasons[reason] = self.fallback_reasons.get(reason,0)+1
        else:
            self.lifecycle['guided_passes'] += 1

    def end_forward(self):
        if self.guided:
            try:
                self.scheduler.end_pass()
            except Exception:
                self.abort_forward('incomplete_pass')
                raise

    def abort_forward(self, reason):
        if getattr(self, 'oracle_trace', None) is not None:
            self.oracle_trace.abort()
        self.cache.drain_transfers()
        if self.scheduler.active:
            self.scheduler.abort_pass()
            self.lifecycle['resets'] += 1
            self.fallback_reasons[reason] = self.fallback_reasons.get(reason,0)+1

    def _memlog(self):
        # Diagnostic side log (bottleneck prototype, off unless VPR_MEMLOG names a file): GPU allocator state at
        # every diagnostics call, to see whether slow requests coincide with allocator activity or a full device.
        import os
        path = os.getenv('VPR_MEMLOG')
        if not path:
            return
        try:
            import json, time, torch
            free, total = torch.cuda.mem_get_info(); s = torch.cuda.memory_stats()
            row = dict(t=time.time(), free=free, total=total,
                       allocated=s.get('allocated_bytes.all.current'), reserved=s.get('reserved_bytes.all.current'),
                       peak_allocated=s.get('allocated_bytes.all.peak'), peak_reserved=s.get('reserved_bytes.all.peak'),
                       alloc_retries=s.get('num_alloc_retries'), ooms=s.get('num_ooms'),
                       device_allocs=s.get('num_device_alloc'), device_frees=s.get('num_device_free'),
                       allocations=s.get('allocation.all.allocated'), segments=s.get('segment.all.current'),
                       inactive_split=s.get('inactive_split_bytes.all.current'))
            with open(path, 'a') as f:
                f.write(json.dumps(row) + '\n')
        except Exception:
            pass

    def diagnostics(self):
        self._memlog()
        transfer = self.cache.transfer_backend
        return dict(oracle=self.oracle_trace.diagnostics() if getattr(self, 'oracle_trace', None) else None,
                    async_metrics=transfer.metrics.snapshot() if transfer and transfer.metrics else None,
                    transfer_mode=self.transfer_mode,
                    async_lifecycle=transfer.lifecycle.snapshot() if transfer else None,
                    eviction_policy=self.scheduler.eviction_policy,
                    guided=self.guided, lifecycle=dict(self.lifecycle),
                    prefetch_budget=self.prefetch_budget,
                    active_prefetch_budget=self.scheduler.predicted_per_layer,
                    cache_capacity=self.store.capacity,
                    configured_capacity=getattr(self.store,'configured_capacity',self.store.capacity),
                    cache_allocated_bytes=self.store.allocated_bytes,
                    expert_slot_bytes=self.store.slot_bytes,
                    occupied_slots=len(self.cache.resident),
                    peak_occupancy=self.cache.peak_occupancy,
                    cache_pointers=[b.data_ptr() for b in self.store.buffers],
                    fallback_reasons=dict(self.fallback_reasons), scheduler=dict(self.scheduler.metrics),
                    transfer_timing=dict(self.store.timing),
                    load_lifecycle=self.cache.tracker.diagnostics(),
                    cache_loads=self.cache.loads, cache_hits=self.cache.hits,
                    cache_misses=self.cache.misses, cache_evictions=self.cache.evictions)

    def apply(self, layer_id, x, weights, ids):
        from .execution import execute_routed, vllm_unquantized_kernel
        scheduler = self.scheduler
        if self.guided and not scheduler.active:
            raise RuntimeError('Guided layer execution requires runner-owned pass initialization')
        if not self.guided and layer_id == 0:
            if scheduler.active:
                raise RuntimeError('Previous model forward did not finish; reset explicitly')
            scheduler.begin_pass(None)
        try:
            output = execute_routed(scheduler, layer_id, x, weights, ids, vllm_unquantized_kernel)
            self.executed_layers.add(layer_id)
            if not self.guided and layer_id == scheduler.layers-1:
                scheduler.end_pass()
            return output
        except Exception:
            if not scheduler.active:
                # execute_routed already aborts on kernel failures.
                self.lifecycle['resets'] += 1
                self.fallback_reasons['layer_execution_error'] = self.fallback_reasons.get('layer_execution_error',0)+1
            else:
                self.abort_forward('layer_execution_error')
            raise


def bind_cached_execution(model, budget_bytes=None):
    from vllm.model_executor.layers.fused_moe.cpu_backed import CPUBackedMoEMethod
    methods = [m.quant_method for m in model.modules()
               if isinstance(getattr(m, 'quant_method', None), CPUBackedMoEMethod)]
    if not methods:
        return
    if hasattr(model, '_residency_execution'):
        raise RuntimeError('Execution is already bound; weight reload is unsupported')
    execution = CachedExecution(model, budget_bytes)
    model._residency_execution = execution
    for method in methods:
        method.cached_execution = execution
