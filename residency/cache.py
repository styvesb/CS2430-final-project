"""Fixed-allocation expert storage. Policy lives in scheduler.py."""
from __future__ import annotations

from . import execution_trace as xt
import os
import torch
from collections import OrderedDict
from time import perf_counter_ns


class TorchExpertStore:
    """Own CPU weights and fixed device slots; never allocate GPU weights on load.

    weights maps (layer, expert) to tuples of identically shaped tensors.
    CPU sources must remain immutable for the lifetime of this store. Pinning
    copies pageable sources once, and preserves already pinned allocations.
    device='cpu' is explicitly supported for correctness tests only.
    """

    def __init__(self, weights, budget_bytes, *, device="cuda", pin_memory=True):
        if not weights:
            raise ValueError("No expert weights")
        self.timing = dict(pre_copy_wait_ns=0, blocking_copy_ns=0, post_copy_wait_ns=0)
        for kind in ('speculative', 'mandatory', 'unclassified'):
            for phase in ('pre_copy_wait', 'blocking_copy', 'post_copy_wait', 'eviction_wait'):
                self.timing[kind+'_'+phase+'_ns'] = 0
        self.timing_kind = 'unclassified'
        self.device = torch.device(device)
        sample = next(iter(weights.values()))
        if not sample:
            raise ValueError("Empty expert")
        layout = [(tuple(t.shape), t.dtype) for t in sample]
        for key, tensors in weights.items():
            if (len(key) != 2 or any(type(i) is not int or i < 0 for i in key)
                    or [(tuple(t.shape), t.dtype) for t in tensors] != layout
                    or any(t.device.type != "cpu" for t in tensors)):
                raise ValueError("Expected uniform CPU expert tensors and integer keys")
        self.slot_bytes = sum(t.numel() * t.element_size() for t in sample)
        if self.slot_bytes == 0 or budget_bytes < self.slot_bytes:
            raise ValueError("Budget must hold at least one nonempty expert")
        self.capacity = min(int(budget_bytes // self.slot_bytes), len(weights))
        self.allocated_bytes = self.capacity * self.slot_bytes
        # Optional paging (bottleneck prototype): split the pool into equal pages,
        # each serving a contiguous layer range, so that all experts of one layer
        # live in one page of VPR_EXPERT_PAGE_SLOTS slots and the fused kernel can
        # be given that page alone. Unset or 0 keeps the single shared pool.
        page = int(os.getenv('VPR_EXPERT_PAGE_SLOTS', '0'))
        self.layer_count = 1 + max(key[0] for key in weights)
        if page < 0 or (page and (self.capacity % page or self.capacity // page > self.layer_count)):
            raise ValueError("Page size must divide capacity, with at most one page per layer")
        self.page_slots = page or self.capacity
        self.pages = self.capacity // self.page_slots
        self.weights = {
            key: tuple(t.detach().pin_memory() if pin_memory and self.device.type == "cuda"
                       and not t.is_pinned() else t.detach() for t in tensors)
            for key, tensors in weights.items()
        }
        self.buffers = tuple(torch.empty((self.capacity, *shape), dtype=dtype,
                                         device=self.device) for shape, dtype in layout)
        self.device = self.buffers[0].device

    def page_of(self, key):
        return key[0] * self.pages // self.layer_count

    def open_transfer_backend(self, mode=None, *, debug_trace=None):
        """Explicit isolated API only; existing runtime load() stays synchronous."""
        from .cuda_transfer import open_transfer_backend
        return open_transfer_backend(self, mode, debug_trace=debug_trace)

    @xt.observed('store.synchronize')
    def synchronize(self):
        # Conservative device synchronization also fences a previous consumer
        # before a slot is reused, including callbacks using another stream.
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def load(self, key, slot):
        backend = getattr(self, '_isolated_transfer_backend', None)
        if backend is not None and backend.mode == 'async':
            raise RuntimeError('Async store requires exclusive transfer-backend access')
        start = perf_counter_ns()
        self.synchronize()
        ready = perf_counter_ns()
        for destination, source in zip(self.buffers, self.weights[key]):
            destination[slot].copy_(source, non_blocking=False)
        copied = perf_counter_ns()
        self.synchronize()
        end = perf_counter_ns()
        self.timing['pre_copy_wait_ns'] += ready-start
        self.timing['blocking_copy_ns'] += copied-ready
        self.timing['post_copy_wait_ns'] += end-copied
        for phase, elapsed in (('pre_copy_wait', ready-start),
                               ('blocking_copy', copied-ready), ('post_copy_wait', end-copied)):
            self.timing[self.timing_kind+'_'+phase+'_ns'] += elapsed


class ExpertCache:
    def __init__(self, store, *, transfer_backend=None):
        self.store = store
        self.transfer_backend = transfer_backend
        self.readers = {}
        self.attribution_generation = 0
        self.resident = {}
        self.load_origin = {}
        # Ordered oldest-touch first, so the scheduler can find an LRU victim
        # without scanning every resident expert.
        self.recency = OrderedDict()
        # Paged pool only: per-page recency (same order as recency, restricted
        # to the page), which also gives each page's occupancy.
        self.pages = getattr(store, 'pages', 1)
        self.page_recency = [OrderedDict() for _ in range(self.pages)] if self.pages > 1 else None
        self.clock = 0
        # Optional dense residency bitmap (index layer*experts+expert), kept only
        # when a scheduler asks for it (expected-next-use eviction).
        self.resident_mask = None
        self.mask_experts = 0
        self.hits = self.misses = self.loads = self.evictions = 0
        self.peak_occupancy = 0
        from .load_tracking import LoadTracker
        self.tracker = LoadTracker()

    @property
    def capacity(self):
        return self.store.capacity

    @property
    def group_capacity(self):
        """Most distinct experts one layer's token group may hold at once."""
        return self.store.page_slots if self.pages > 1 else self.capacity

    def full_for(self, key):
        """True when admitting key needs a victim: its page (or the pool) is full."""
        if self.pages == 1:
            return len(self.resident) == self.capacity
        return len(self.page_recency[self.store.page_of(key)]) == self.store.page_slots

    def enable_mask(self, layers, experts):
        import numpy as np
        self.resident_mask = np.zeros(layers * experts, dtype=bool)
        self.mask_experts = experts
        for layer, expert in self.resident:
            self.resident_mask[layer * experts + expert] = True

    def _mask(self, key, value):
        if self.resident_mask is not None:
            self.resident_mask[key[0] * self.mask_experts + key[1]] = value

    def touch(self, key):
        self.clock += 1
        self.recency[key] = self.clock
        self.recency.move_to_end(key)
        if self.pages > 1:
            page = self.page_recency[self.store.page_of(key)]
            page[key] = self.clock
            page.move_to_end(key)

    def admit(self, key, victim=None, *, kind='unclassified'):
        if self.transfer_backend is not None:
            return self._admit_async(key, victim, kind)
        if self.pages > 1:
            raise RuntimeError('Paged slot pool requires the async transfer backend')
        if key not in self.store.weights:
            raise KeyError(key)
        if key in self.resident:
            return self.resident[key]
        load_id = self.tracker.reserve_id()
        if len(self.resident) == self.capacity:
            if victim not in self.resident:
                raise ValueError("Full cache needs an explicit resident victim")
            start = perf_counter_ns()
            self.store.synchronize()
            self.store.timing[kind+'_eviction_wait_ns'] += perf_counter_ns()-start
            self.tracker.evict(victim, dict(load_id=load_id, key=key, origin=kind))
            slot = self.resident.pop(victim)
            self._mask(victim, False)
            self.recency.pop(victim, None)
            self.load_origin.pop(victim, None)
            self.evictions += 1
            if xt.active(): xt.cache_snapshot(self, 'sync.eviction', victim=victim)
        else:
            slot = next(i for i in range(self.capacity) if i not in self.resident.values())
        # Publish only after all tensors have arrived; failed copies leave a
        # free slot, never a mapping to partially overwritten weights.
        if xt.active():
            xt.emit('transfer.sync.reserved', __name__, layer_id=key[0], expert_id=key[1], cache_slot_id=slot, transfer_id=f'sync{load_id}', payload={'reason':kind, 'bytes':self.store.slot_bytes, 'source':'pinned_cpu', 'destination':str(self.store.device)})
            xt.cache_snapshot(self, 'sync.reserved', reservation={'slot_id':slot, 'layer_id':key[0], 'expert_id':key[1], 'state':'RESERVED'})
        self.store.timing_kind = kind
        try:
            with xt.scope('transfer.sync.copy', __name__, gpu=True, transfer_id=f'sync{load_id}', layer_id=key[0], expert_id=key[1], cache_slot_id=slot):
                self.store.load(key, slot)
        finally:
            self.store.timing_kind = 'unclassified'
        self.resident[key] = slot
        self._mask(key, True)
        self.peak_occupancy = max(self.peak_occupancy, len(self.resident))
        self.load_origin[key] = 'unclassified'
        self.loads += 1
        self.tracker.loaded(key, load_id, kind)
        self.touch(key)
        if xt.active():
            xt.emit('transfer.sync.ready', __name__, transfer_id=f'sync{load_id}', layer_id=key[0], expert_id=key[1], cache_slot_id=slot)
            xt.cache_snapshot(self, 'sync.ready')
        return slot

    def _admit_async(self, key, victim, kind):
        from .transfer_lifecycle import Attribution
        if key in self.resident:
            return self.resident[key]
        backend = self.transfer_backend
        old = None
        if self.full_for(key):
            if victim not in self.resident or (
                    self.pages > 1 and self.store.page_of(victim) != self.store.page_of(key)):
                raise ValueError('Full cache needs the selected victim')
            old = backend.lifecycle.resident_handle(victim)
            backend.make_reusable(old, speculative=kind == 'speculative')
            backend.evict(old, reap=False)
        attribution = Attribution('worker', self.attribution_generation, self.tracker.pass_id)
        handle = backend.load(key, kind, attribution, retiring=old)
        load_id = self.tracker.reserve_id()
        if old is not None:
            self.tracker.evict(victim, dict(load_id=load_id,key=key,origin=kind))
            self.resident.pop(victim);self.recency.pop(victim,None);self.load_origin.pop(victim,None)
            if self.pages > 1: self.page_recency[self.store.page_of(victim)].pop(victim)
            self._mask(victim, False)
            self.evictions += 1
        self.resident[key] = handle.slot
        self._mask(key, True)
        self.load_origin[key] = kind
        self.loads += 1
        self.peak_occupancy = max(self.peak_occupancy,len(self.resident))
        self.tracker.loaded(key,load_id,kind)
        self.touch(key)
        if self.pages > 1 and (sum(map(len, self.page_recency)) != len(self.resident)
                or handle.slot // self.store.page_slots != self.store.page_of(key)):
            raise RuntimeError('Paged slot accounting diverged')
        if xt.active(): xt.cache_snapshot(self, 'async.logical_mapping')
        return handle.slot

    def acquire_group(self, keys):
        if self.transfer_backend is None:
            self.store.synchronize()
            return
        if self.transfer_backend.fast_groups():
            new = [key for key in sorted(keys) if key not in self.readers]
            for key, pair in zip(new, self.transfer_backend.acquire_group(new)):
                self.readers[key] = pair
            return
        for key in sorted(keys):
            if key in self.readers:
                continue  # Repeated ensure within one locked group shares its reader.
            handle = self.transfer_backend.demand(key)
            self.readers[key] = (handle,self.transfer_backend.acquire(handle))

    def release_group(self):
        if self.transfer_backend is None:
            self.store.synchronize()
            return
        if self.transfer_backend.fast_groups():
            self.transfer_backend.release_group(list(self.readers.values()))
            self.readers.clear()
            return
        for handle,reader in list(self.readers.values()):
            self.transfer_backend.release(handle,reader)
        self.readers.clear()
        self.transfer_backend.poll(snapshot=False)

    def drain_transfers(self, *, cold=False):
        if self.transfer_backend is not None:
            self.release_group()
            self.transfer_backend.drain('cold' if cold else 'warm')
            if cold:
                self.resident.clear();self.recency.clear();self.load_origin.clear()
                if self.pages > 1:
                    for page in self.page_recency: page.clear()
                if self.resident_mask is not None: self.resident_mask[:] = False
            self.attribution_generation += 1
