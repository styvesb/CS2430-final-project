"""Metadata-only transfer lifetime contract; no CUDA or runtime activation."""
from __future__ import annotations

from . import execution_trace as xt
from collections import Counter
import heapq
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol


class LifecycleError(RuntimeError):
    pass


class WouldBlock(LifecycleError):
    pass


class StaleLoad(LifecycleError):
    pass


class Completion(Protocol):
    error: str | None

    def query(self) -> bool: ...


class ManualEvent:
    """A completion means the operation has stopped touching storage, even on error."""
    def __init__(self):
        self.done = False
        self.error = None

    def complete(self, error=None):
        if self.done:
            raise LifecycleError('Event already completed')
        self.error = error
        self.done = True

    def query(self):
        return self.done


@dataclass(frozen=True)
class Attribution:
    request_id: str
    request_generation: int
    pass_id: int

    def __post_init__(self):
        if (not isinstance(self.request_id, str) or not self.request_id
                or type(self.request_generation) is not int or self.request_generation < 0
                or type(self.pass_id) is not int or self.pass_id < 0):
            raise ValueError('Invalid request generation/pass attribution')


@dataclass(frozen=True)
class LoadIdentity:
    key: tuple[int, int]
    slot: int
    generation: int
    load_id: int
    origin: str
    attribution: Attribution


class State(str, Enum):
    EMPTY = 'EMPTY'
    LOADING = 'LOADING'
    READY = 'READY'
    RETIRING = 'RETIRING'


@dataclass
class _Slot:
    generation: int = 0
    handle: LoadIdentity | None = None
    state: State = State.EMPTY
    submitted: bool = False
    settled: bool = False
    event: Completion | None = None
    readers: dict = field(default_factory=dict)
    predecessor: _Slot | None = None


class TransferLifecycle:
    def __init__(self, capacity, *, max_readers=None, page_slots=None, page_of=None):
        if type(capacity) is not int or capacity < 1:
            raise ValueError('Positive integer capacity required')
        self.capacity = capacity
        self.max_readers = capacity if max_readers is None else max_readers
        if type(self.max_readers) is not int or self.max_readers < 1:
            raise ValueError('Positive reader bound required')
        self._slots = [_Slot() for _ in range(capacity)]
        self._resident = {}
        # Capacity-independent bookkeeping (same decisions as full scans):
        # _attention holds the only slot indices whose poll can change state
        # (LOADING, RETIRING, has readers or a retained predecessor); _empty is
        # a min-heap of EMPTY slot indices, so reserve still takes the lowest;
        # _reader_total mirrors the summed reader records of every slot.
        self._attention = set()
        # Paged pool: one heap per page; reserve takes the lowest EMPTY slot of
        # the page that page_of(key) names. Default is one page (the whole pool).
        self._page_slots = capacity if page_slots is None else page_slots
        if (type(self._page_slots) is not int or self._page_slots < 1 or capacity % self._page_slots
                or (self._page_slots != capacity and page_of is None)):
            raise ValueError('Page size must divide capacity and come with a page function')
        self._page_of = page_of if self._page_slots != capacity else None
        self._empty = [list(range(start, start + self._page_slots))
                       for start in range(0, capacity, self._page_slots)]
        self._reader_total = 0
        self._next_load = self._next_reader = 0
        self.counts = Counter()
        self._control = None
        self.closed = False

    def _live(self):
        if self.closed or self._control is not None:
            raise LifecycleError('Lifecycle is closed or draining')

    def _slot(self, handle):
        if not isinstance(handle, LoadIdentity) or not 0 <= handle.slot < self.capacity:
            raise StaleLoad('Invalid load handle')
        slot = self._slots[handle.slot]
        if slot.handle is not handle:
            raise StaleLoad('Stale load generation/identity')
        return slot

    @property
    def resident(self):
        return dict(self._resident)

    def resident_handle(self, key):
        """Current handle for one resident key, without copying the mapping."""
        return self._resident[key]

    def state(self, handle):
        return self._slot(handle).state

    def reserve(self, key, origin, attribution, *, victim=None):
        self._live()
        if (not isinstance(key, tuple) or len(key) != 2
                or any(type(i) is not int or i < 0 for i in key)
                or origin not in ('mandatory', 'speculative')
                or not isinstance(attribution, Attribution)):
            raise ValueError('Invalid expert, origin or attribution')
        self.poll()
        if key in self._resident:
            self.counts['duplicate_admissions'] += 1
            if xt.active(): xt.transition(self, 'duplicate', self._resident[key])
            return self._resident[key]
        if victim is not None:
            self.evict(victim)
        heap = self._empty[self._page_of(key) if self._page_of is not None else 0]
        while heap:
            index = heapq.heappop(heap)
            slot = self._slots[index]
            if slot.state != State.EMPTY:
                continue  # defensive: stale heap entry
            slot.generation += 1
            self._next_load += 1
            handle = LoadIdentity(key, index, slot.generation, self._next_load, origin, attribution)
            slot.handle, slot.state = handle, State.LOADING
            self._resident[key] = handle
            self._attention.add(index)
            self.counts['reserved'] += 1
            if xt.active(): xt.transition(self, 'reserve', handle)
            return handle
        raise WouldBlock('No physically reusable slot; poll/drain and retry')

    def _records(self):
        for slot in self._slots:
            if slot.predecessor is not None:
                yield slot.predecessor
            yield slot

    def reserve_ordered(self, key, origin, attribution, retiring, establish_dependencies):
        """One successor per physical slot, ordered after established completions.

        Caller supplies the same victim decision; this method never selects one.
        The old handle becomes stale, but its writes/readers remain accounted.
        """
        self._live()
        if (not isinstance(key, tuple) or len(key) != 2
                or any(type(i) is not int or i < 0 for i in key)
                or origin not in ('mandatory', 'speculative')
                or not isinstance(attribution, Attribution)):
            raise ValueError('Invalid expert, origin or attribution')
        if key in self._resident:
            self.counts['duplicate_admissions'] += 1
            if xt.active(): xt.transition(self, 'duplicate', self._resident[key])
            return self._resident[key]
        old = self._slot(retiring)
        if old.state != State.RETIRING:
            raise LifecycleError('Ordered reuse requires logical eviction first')
        if old.predecessor is not None:
            raise WouldBlock('Only one retiring predecessor per slot is allowed')
        if any(event is None for event in old.readers.values()):
            raise WouldBlock('Reader completion must be established before reuse')
        dependencies = list(old.readers.values())
        if old.submitted and not old.settled:
            dependencies.insert(0, old.event)
        # Callback must establish all waits before any physical writes are allowed.
        establish_dependencies(tuple(dependencies))
        self._next_load += 1
        handle = LoadIdentity(key, retiring.slot, old.generation+1, self._next_load,
                              origin, attribution)
        self._slots[retiring.slot] = _Slot(generation=handle.generation, handle=handle,
            state=State.LOADING, predecessor=old)
        self._attention.add(retiring.slot)
        self._resident[key] = handle
        self.counts['reserved'] += 1
        self.counts['ordered_replacements'] += 1
        if xt.active(): xt.transition(self, 'reserve_ordered', handle)
        return handle

    @staticmethod
    def _validate_event(event):
        if not callable(getattr(event, 'query', None)) or not hasattr(event, 'error'):
            raise LifecycleError('Completion must expose query() and error')

    def submit(self, handle, event):
        slot = self._slot(handle)
        if slot.state != State.LOADING or slot.submitted:
            raise LifecycleError('Submit requires an unsubmitted LOADING reservation')
        self._validate_event(event)
        slot.event, slot.submitted = event, True
        self.counts['submitted'] += 1
        if xt.active(): xt.transition(self, 'submit', handle)

    def demand(self, key):
        self._live()
        self.poll()
        handle = self._resident.get(key)
        if handle is None:
            raise KeyError(key)
        self.counts['in_flight_hits' if self.state(handle) == State.LOADING else 'ready_hits'] += 1
        return handle

    def acquire(self, handle, *, establish_dependency=None):
        self._live()
        self.poll()
        slot = self._slot(handle)
        if slot.state not in (State.LOADING, State.READY):
            raise LifecycleError('Acquire requires READY or submitted LOADING')
        if slot.state == State.LOADING and (not slot.submitted or establish_dependency is None):
            raise WouldBlock('Transfer not ready')
        if self._reader_total >= self.max_readers:
            raise WouldBlock('Reader metadata bound reached')
        if slot.state == State.LOADING:
            # The backend establishes a GPU-side wait, not host completion.
            establish_dependency(slot.event)
            self.counts['dependency_acquisitions'] += 1
        self._next_reader += 1
        slot.readers[self._next_reader] = None
        self._reader_total += 1
        self._attention.add(handle.slot)
        if xt.active(): xt.transition(self, 'acquire', handle, safe_via_dependency=slot.state == State.LOADING, reader_id=self._next_reader)
        self.counts['acquired'] += 1
        return self._next_reader

    def acquire_group(self, keys, establish_dependency):
        """demand()+acquire() for a whole demand group with one poll (opt-in fast path).

        Same reader records, dependencies and counters as the per-key calls; the
        only difference is that slot states are observed once for the group.
        """
        self._live()
        self.poll()
        if self._reader_total + len(keys) > self.max_readers:
            raise WouldBlock('Reader metadata bound reached')
        acquired = []
        for key in keys:
            handle = self._resident.get(key)
            if handle is None:
                raise KeyError(key)
            slot = self._slots[handle.slot]
            if slot.handle is not handle or slot.state not in (State.LOADING, State.READY):
                raise LifecycleError('Acquire requires READY or submitted LOADING')
            if slot.state == State.LOADING:
                if not slot.submitted:
                    raise WouldBlock('Transfer not ready')
                self.counts['in_flight_hits'] += 1
                establish_dependency(handle, slot.event)
                self.counts['dependency_acquisitions'] += 1
            else:
                self.counts['ready_hits'] += 1
            self._next_reader += 1
            slot.readers[self._next_reader] = None
            self._reader_total += 1
            self._attention.add(handle.slot)
            self.counts['acquired'] += 1
            acquired.append((handle, self._next_reader))
        return acquired

    def release_group(self, pairs, event):
        """release() for every reader of a group, all bound to one completion event."""
        self._validate_event(event)
        for handle, reader in pairs:
            slot = self._slot(handle)
            if reader not in slot.readers or slot.readers[reader] is not None:
                raise LifecycleError('Unknown or already released reader')
            slot.readers[reader] = event

    def release(self, handle, reader, event):
        slot = self._slot(handle)
        if reader not in slot.readers or slot.readers[reader] is not None:
            raise LifecycleError('Unknown or already released reader')
        self._validate_event(event)
        slot.readers[reader] = event
        if xt.active(): xt.transition(self, 'release', handle, reader_id=reader)

    def evict(self, handle, *, reap=True):
        slot = self._slot(handle)
        if slot.state not in (State.LOADING, State.READY):
            raise LifecycleError('Eviction requires logical residency')
        if any(event is None for event in slot.readers.values()):
            raise WouldBlock('Execution acquisition not released')
        self._resident.pop(handle.key)
        slot.state = State.RETIRING
        self._attention.add(handle.slot)
        self.counts['evicted'] += 1
        if xt.active(): xt.transition(self, 'evict', handle)
        if reap:
            self.poll()

    def poll(self):
        # Slots outside _attention are EMPTY, or READY with no readers and no
        # predecessor; polling those is a no-op, so visiting only _attention
        # (in index order) is equivalent to the full scan.
        if not self._attention:
            return
        for index in sorted(self._attention):
            slot = self._slots[index]
            if slot.predecessor is not None:
                self._poll_record(slot.predecessor)
                if slot.predecessor.state == State.EMPTY:
                    slot.predecessor = None
                    if xt.active(): xt.transition(self, 'predecessor_retired', slot.handle)
            before = slot.state
            self._poll_record(slot)
            if slot.state == State.EMPTY and before != State.EMPTY:
                heapq.heappush(self._empty[index // self._page_slots], index)
            if (slot.predecessor is None and not slot.readers
                    and slot.state in (State.EMPTY, State.READY)):
                self._attention.discard(index)

    def _poll_record(self, slot):
        if slot.state == State.EMPTY:
            return
        if slot.submitted and not slot.settled and slot.event.query():
            slot.settled = True
            if xt.active(): xt.transition(self, 'completion_observed', slot.handle, failed=slot.event.error is not None)
            failed = slot.event.error is not None
            self.counts['failed' if failed else 'completed'] += 1
            slot.event = None
            if failed:
                if self._resident.get(slot.handle.key) is slot.handle:
                    self._resident.pop(slot.handle.key)
                slot.state = State.RETIRING
                if xt.active(): xt.transition(self, 'failed', slot.handle)
        # Even a spuriously early successor event cannot bypass old readers.
        if slot.state == State.LOADING and slot.settled and slot.predecessor is None:
            slot.state = State.READY
            if xt.active(): xt.transition(self, 'ready', slot.handle)
        for reader, event in list(slot.readers.items()):
            if event is not None and event.query():
                if event.error is not None:
                    raise LifecycleError('Reader failure: safe completion requires backend recovery')
                del slot.readers[reader]
                self._reader_total -= 1
                if xt.active(): xt.transition(self, 'reader_completed', slot.handle, reader_id=reader)
                self.counts['readers_completed'] += 1
        if (slot.state == State.RETIRING and not slot.readers and slot.predecessor is None
                and (not slot.submitted or slot.settled)):
            if not slot.submitted:
                self.counts['canceled_before_submit'] += 1
                if xt.active(): xt.transition(self, 'canceled_before_submit', slot.handle)
            generation = slot.generation
            retired = slot.handle
            slot.__dict__.update(_Slot(generation=generation).__dict__)
            if xt.active(): xt.transition(self, 'empty', retired)

    def reset(self, *, warm=False):
        return self._drain('warm' if warm else 'cold')

    def abort(self):
        return self._drain('abort')

    def switch_mode(self):
        return self._drain('mode')

    def close(self):
        return self._drain('close')

    def _drain(self, operation):
        if self.closed:
            if operation == 'close':
                return True
            raise LifecycleError('Lifecycle closed')
        if self._control not in (None, operation):
            raise LifecycleError('Different drain already pending')
        self._control = operation
        self.poll()
        for slot in self._slots:
            if slot.state == State.LOADING and not slot.submitted:
                self.evict(slot.handle)
        if any((s.submitted and not s.settled) or s.readers for s in self._records()):
            return False
        if operation in ('cold', 'abort', 'close'):
            for slot in self._slots:
                if slot.state == State.READY:
                    self.evict(slot.handle)
        self.closed = operation == 'close'
        if xt.active(): xt.transition(self, 'drain.'+operation)
        self._control = None
        return True

    def snapshot(self):
        pending = sum(s.submitted and not s.settled for s in self._records())
        unsubmitted = sum(s.state != State.EMPTY and not s.submitted for s in self._records())
        return dict(counts=dict(self.counts), pending=pending, unsubmitted=unsubmitted,
                    occupied=sum(s.state != State.EMPTY for s in self._slots),
                    readers=sum(len(s.readers) for s in self._records()),
                    states=[s.state.value for s in self._slots], closed=self.closed,
                    retained_predecessors=sum(s.predecessor is not None for s in self._slots),
                    metadata_records=sum(s.state != State.EMPTY for s in self._records()))

    def load_synchronously(self, store, handle):
        event = ManualEvent()
        self.submit(handle, event)
        try:
            store.load(handle.key, handle.slot)
        except Exception as error:
            event.complete(str(error))
            self.poll()
            raise
        event.complete()
        self.poll()
