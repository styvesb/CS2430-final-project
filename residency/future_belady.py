"""Whole-request future access for Belady eviction, prefill included, with an O(experts) vectorised victim lookup.

The older `FutureAccessIndex` (residency/belady.py) only knows the verify passes of the oracle trace, so evictions during the
prefill forward fall back to the default rule, and each lookup scans the resident set in Python. This module records the routed
experts of EVERY MoE layer call of a request ('record'), then replays them as perfect future knowledge ('replay'):

  * the access stream is the exact sequence of execute_routed layer calls, split into the same greedy token groups
    execute_routed uses, so the future is the real one (greedy decoding makes it reproducible; the runner already asserts token IDs);
  * `nxt[key]` = the first event >= the current one that needs `key`; it is advanced incrementally, so a victim is
    one masked argmax over 6,144 entries instead of a scan of every resident expert;
  * ties (equally distant next use, typically 'never used again') are all optimal with known future; the lowest index is taken.

Replay checks every call against the recording. A mismatch never silently degrades: it is counted (`misaligned`) and the request
falls back to the default eviction rule from then on, which the diagnostics report.
"""
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

SCHEMA = 'full-forward-v1'
NEVER = 1 << 30
NO_CANDIDATE = object()      # victim(): nothing is evictable right now (a legitimate answer, not a trace failure)


def partition(rows, group_capacity):
    """Greedy token groups whose expert union fits, exactly as residency.execution.execute_routed."""
    groups, start = [], 0
    while start < len(rows):
        end, needed = start, set()
        while end < len(rows) and len(needed | set(rows[end])) <= group_capacity:
            needed.update(rows[end])
            end += 1
        groups.append(sorted(needed))
        start = end
    return groups


class FullForwardTrace:
    def __init__(self, path, mode, layers=48, experts=128):
        if mode not in ('record', 'replay'):
            raise ValueError(mode)
        self.path, self.mode, self.layers, self.experts = Path(path), mode, layers, experts
        self.cursor = 0
        self.misaligned = 0
        self.valid = True
        self.in_call = False
        self.pos = 0
        self.stats = dict(lookups=0, fallbacks=0, lookup_ns=0, hook_ns=0)
        self._file = None
        if mode == 'record':
            self._file = self.path.open('x')           # never overwrite a recording
            self._file.write(json.dumps(dict(schema=SCHEMA, layers=layers, experts=experts)) + '\n')
        else:
            with self.path.open() as f:
                header = json.loads(next(f))
                if header != dict(schema=SCHEMA, layers=layers, experts=experts):
                    raise ValueError('Invalid full-forward trace header')
                self.calls = [json.loads(line) for line in f]
            self.prepared_capacity = None

    # ---- recording ----
    def close(self):
        if self._file is not None:
            self._file.close()
            self._file = None

    # ---- replay preparation (needs the cache's group capacity) ----
    def prepare(self, group_capacity):
        if self.prepared_capacity == group_capacity:
            return self
        E = self.experts
        self.events, self.first_event = [], []
        for call in self.calls:
            self.first_event.append(len(self.events))
            for group in partition(call['rows'], group_capacity):
                self.events.append(np.fromiter((call['l'] * E + e for e in group), dtype=np.int64))
        last = np.full(self.layers * E, NEVER, dtype=np.int64)
        self.succ = [None] * len(self.events)
        for t in range(len(self.events) - 1, -1, -1):          # next occurrence after t, per key of event t
            keys = self.events[t]
            self.succ[t] = last[keys].copy()
            last[keys] = t
        self.first_occurrence = last
        self.prepared_capacity = group_capacity
        return self

    def attach(self, scheduler):
        if scheduler.cache.resident_mask is None:
            scheduler.cache.enable_mask(self.layers, self.experts)
        scheduler.full_trace = self
        scheduler.eviction_policy = 'belady'

    def reset(self):
        """Call before every request (cold start of the access stream)."""
        self.cursor, self.misaligned, self.valid, self.in_call = 0, 0, True, False
        self.nxt = self.first_occurrence.copy()
        self.applied = 0
        self.pos = 0
        self.stats = dict(lookups=0, fallbacks=0, lookup_ns=0, hook_ns=0)

    # ---- hooks called from execute_routed ----
    def layer(self, layer_id, rows):
        start = perf_counter_ns()
        try:
            self._layer(layer_id, rows)
        finally:
            self.stats['hook_ns'] += perf_counter_ns() - start

    def _layer(self, layer_id, rows):
        if self.mode == 'record':
            self._file.write(json.dumps(dict(l=int(layer_id), rows=[[int(e) for e in r] for r in rows])) + '\n')
            self._file.flush()
            return
        call = self.calls[self.cursor] if self.cursor < len(self.calls) else None
        if call is None or call['l'] != layer_id or call['rows'] != rows:
            self.misaligned += 1
            self.valid = False
            self.in_call = False
            return
        self.pos = self.first_event[self.cursor]
        self.cursor += 1
        self.in_call = True

    def finish_call(self):
        if self.mode != 'replay' or not self.valid:
            return
        self.in_call = False
        self.pos = self.first_event[self.cursor] if self.cursor < len(self.calls) else len(self.events)

    # ---- victim lookup ----
    def _advance(self, event):
        while self.applied < event and self.applied < len(self.events):
            self.nxt[self.events[self.applied]] = self.succ[self.applied]
            self.applied += 1

    def victim(self, scheduler, mandatory):
        """The resident, unlocked (and for prefetches unprotected) key used furthest in the future. None = the trace cannot answer
        (misaligned or exhausted: caller falls back, visibly); NO_CANDIDATE = every resident is locked/protected (caller returns None)."""
        if not self.valid:
            return None
        event = self.pos + (scheduler.belady_group_index if self.in_call else 0)
        if event >= len(self.events):
            return None
        self._advance(event)
        E = self.experts
        mask = scheduler.cache.resident_mask.copy()
        for l, e in scheduler.locked:
            mask[l * E + e] = False
        if not mandatory:
            for l, e in scheduler.protected:
                mask[l * E + e] = False
        if getattr(scheduler.cache, 'pages', 1) > 1:      # paged pool: only residents of the admitted key's page can be evicted
            if scheduler._victim_for is None:
                return None
            mask &= scheduler._page_masks[scheduler.cache.store.page_of(scheduler._victim_for)]
        if not mask.any():
            return NO_CANDIDATE
        # Among equally distant keys (typically 'never used again') every choice is optimal when the future is known, so the
        # first maximal index is taken instead of walking the LRU order: that walk cost more than the rest of the lookup.
        index = int(np.where(mask, self.nxt, -1).argmax())
        return (index // E, index % E)

    def diagnostics(self):
        d = dict(mode=self.mode, misaligned=self.misaligned, valid=self.valid, **self.stats)
        if self.mode == 'replay':
            d.update(calls_replayed=self.cursor, calls_recorded=len(self.calls))
        return d
