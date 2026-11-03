"""Metadata-only transfer lifetime contract; no CUDA or runtime activation."""
from collections import Counter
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


class TransferLifecycle:
    def __init__(self, capacity, *, max_readers=None):
        if type(capacity) is not int or capacity < 1:
            raise ValueError('Positive integer capacity required')
        self.capacity = capacity
        self.max_readers = capacity if max_readers is None else max_readers
        if type(self.max_readers) is not int or self.max_readers < 1:
            raise ValueError('Positive reader bound required')
        self._slots = [_Slot() for _ in range(capacity)]
        self._resident = {}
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
        if slot.handle != handle:
            raise StaleLoad('Stale load generation/identity')
        return slot

    @property
    def resident(self):
        return dict(self._resident)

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
            return self._resident[key]
        if victim is not None:
            self.evict(victim)
        for index, slot in enumerate(self._slots):
            if slot.state == State.EMPTY:
                slot.generation += 1
                self._next_load += 1
                handle = LoadIdentity(key, index, slot.generation, self._next_load, origin, attribution)
                slot.handle, slot.state = handle, State.LOADING
                self._resident[key] = handle
                self.counts['reserved'] += 1
                return handle
        raise WouldBlock('No physically reusable slot; poll/drain and retry')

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

    def demand(self, key):
        self._live()
        self.poll()
        handle = self._resident.get(key)
        if handle is None:
            raise KeyError(key)
        self.counts['in_flight_hits' if self.state(handle) == State.LOADING else 'ready_hits'] += 1
        return handle

    def acquire(self, handle):
        self._live()
        self.poll()
        slot = self._slot(handle)
        if slot.state == State.LOADING:
            raise WouldBlock('Transfer not ready')
        if slot.state != State.READY:
            raise LifecycleError('Acquire requires READY')
        if sum(len(s.readers) for s in self._slots) >= self.max_readers:
            raise WouldBlock('Reader metadata bound reached')
        self._next_reader += 1
        slot.readers[self._next_reader] = None
        self.counts['acquired'] += 1
        return self._next_reader

    def release(self, handle, reader, event):
        slot = self._slot(handle)
        if reader not in slot.readers or slot.readers[reader] is not None:
            raise LifecycleError('Unknown or already released reader')
        self._validate_event(event)
        slot.readers[reader] = event

    def evict(self, handle):
        slot = self._slot(handle)
        if slot.state not in (State.LOADING, State.READY):
            raise LifecycleError('Eviction requires logical residency')
        if any(event is None for event in slot.readers.values()):
            raise WouldBlock('Execution acquisition not released')
        self._resident.pop(handle.key)
        slot.state = State.RETIRING
        self.counts['evicted'] += 1
        self.poll()

    def poll(self):
        for slot in self._slots:
            if slot.state == State.EMPTY:
                continue
            if slot.submitted and not slot.settled and slot.event.query():
                slot.settled = True
                failed = slot.event.error is not None
                self.counts['failed' if failed else 'completed'] += 1
                slot.event = None
                if failed and slot.state != State.RETIRING:
                    self._resident.pop(slot.handle.key)
                    slot.state = State.RETIRING
                elif slot.state == State.LOADING:
                    slot.state = State.READY
            for reader, event in list(slot.readers.items()):
                if event is not None and event.query():
                    if event.error is not None:
                        raise LifecycleError('Reader failure: safe completion requires backend recovery')
                    del slot.readers[reader]
                    self.counts['readers_completed'] += 1
            if (slot.state == State.RETIRING and not slot.readers
                    and (not slot.submitted or slot.settled)):
                if not slot.submitted:
                    self.counts['canceled_before_submit'] += 1
                generation = slot.generation
                slot.__dict__.update(_Slot(generation=generation).__dict__)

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
        if any((s.submitted and not s.settled) or s.readers for s in self._slots):
            return False
        if operation in ('cold', 'abort', 'close'):
            for slot in self._slots:
                if slot.state == State.READY:
                    self.evict(slot.handle)
        self.closed = operation == 'close'
        self._control = None
        return True

    def snapshot(self):
        pending = sum(s.submitted and not s.settled for s in self._slots)
        unsubmitted = sum(s.state == State.LOADING and not s.submitted for s in self._slots)
        return dict(counts=dict(self.counts), pending=pending, unsubmitted=unsubmitted,
                    occupied=sum(s.state != State.EMPTY for s in self._slots),
                    readers=sum(len(s.readers) for s in self._slots),
                    states=[s.state.value for s in self._slots], closed=self.closed)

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
