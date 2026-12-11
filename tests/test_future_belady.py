"""CPU-only: whole-request Belady (prefill included) reaches the optimal load count and degrades visibly, never silently."""
import itertools
import random
import tempfile
import unittest
from pathlib import Path

import torch

from baselines.policy.belady_bound import belady_loads
from residency.cache import ExpertCache, TorchExpertStore
from residency.future_belady import FullForwardTrace, partition
from residency.scheduler import ResidencyScheduler

LAYERS, EXPERTS = 48, 128


def make_calls(seed, forwards=7, prefill_rows=20):
    rng = random.Random(seed)
    popular = [rng.sample(range(EXPERTS), 24) for _ in range(LAYERS)]
    calls = []
    for f in range(forwards):
        n = prefill_rows if f == 0 else 3
        for layer in range(LAYERS):
            rows = [rng.sample(popular[layer], 5) + rng.sample(range(EXPERTS), 3) for _ in range(n)]
            rows = [list(dict.fromkeys(r))[:8] for r in rows]
            rows = [r + [e for e in range(EXPERTS) if e not in r][:8 - len(r)] for r in rows]
            calls.append(dict(l=layer, rows=rows))
    return calls


def write_trace(path, calls):
    trace = FullForwardTrace(path, 'record')
    for c in calls:
        trace.layer(c['l'], c['rows'])
    trace.close()


def run(trace_path, calls, capacity):
    weights = {(l, e): (torch.zeros(1),) for l in range(LAYERS) for e in range(EXPERTS)}
    cache = ExpertCache(TorchExpertStore(weights, capacity * 4, device='cpu', pin_memory=False))
    scheduler = ResidencyScheduler(cache, layers=LAYERS, experts=EXPERTS, eviction_policy='belady')
    trace = FullForwardTrace(trace_path, 'replay').prepare(cache.group_capacity)
    trace.attach(scheduler)
    trace.reset()
    for forward_start in range(0, len(calls), LAYERS):
        scheduler.begin_pass(None)
        for call in calls[forward_start:forward_start + LAYERS]:
            layer, rows = call['l'], call['rows']
            trace.layer(layer, rows)
            scheduler.prepare_layer(layer)
            for group in partition(rows, cache.group_capacity):
                scheduler.ensure_experts(layer, group)
                scheduler.release_experts()
            scheduler.finish_layer(layer)
            trace.finish_call()
        scheduler.end_pass()
    return cache, scheduler, trace


class PagedBeladyTests(unittest.TestCase):
    def test_victim_never_leaves_the_admitted_keys_page(self):
        import types
        import numpy as np
        calls = make_calls(11, forwards=3, prefill_rows=4)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 't.jsonl'
            write_trace(path, calls)
            trace = FullForwardTrace(path, 'replay').prepare(40)
        trace.reset()
        trace.layer(calls[0]['l'], calls[0]['rows'])
        mask = np.zeros(LAYERS * EXPERTS, dtype=bool)
        mask[:] = True                                    # every key resident: both pages offer candidates
        page_masks = [np.arange(LAYERS * EXPERTS) // EXPERTS < 24, np.arange(LAYERS * EXPERTS) // EXPERTS >= 24]
        for admitted in ((3, 5), (40, 7)):
            page = 0 if admitted[0] < 24 else 1
            store = types.SimpleNamespace(page_of=lambda key: 0 if key[0] < 24 else 1)
            sched = types.SimpleNamespace(cache=types.SimpleNamespace(pages=2, resident_mask=mask.copy(), store=store),
                                          locked=set(), protected=set(), belady_group_index=0, _victim_for=admitted, _page_masks=page_masks)
            victim = trace.victim(sched, True)
            self.assertEqual(store.page_of(victim), page)
        sched._victim_for = None
        self.assertIsNone(trace.victim(sched, True))


class FutureBeladyTests(unittest.TestCase):
    def test_reference_matches_exhaustive_optimum(self):
        for seq in ([{1}, {2}, {3}, {1}, {2}, {4}, {1}], [{1, 2}, {3}, {1}, {2, 3}, {4}, {1, 2}]):
            for capacity in (2, 3):
                if any(len(s) > capacity for s in seq):
                    continue
                best = min(self._misses(seq, capacity, plan) for plan in itertools.product(range(capacity), repeat=len(seq)))
                self.assertEqual(belady_loads([{(0, k) for k in s} for s in seq], capacity), best)

    @staticmethod
    def _misses(seq, capacity, plan):
        cache, misses = [], 0
        for step, keys in enumerate(seq):
            for k in sorted(keys):
                if k in cache:
                    continue
                misses += 1
                if len(cache) < capacity:
                    cache.append(k)
                else:
                    candidates = [i for i, c in enumerate(cache) if c not in keys]
                    cache[candidates[plan[step] % len(candidates)]] = k
        return misses

    def test_scheduler_reaches_the_minimum_number_of_loads(self):
        for seed, capacity in ((1, 64), (2, 40), (3, 200)):
            calls = make_calls(seed)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 't.jsonl'
                write_trace(path, calls)
                cache, scheduler, trace = run(path, calls, capacity)
            steps = [{(c['l'], e) for e in g} for c in calls for g in partition(c['rows'], capacity)]
            self.assertEqual(cache.loads, belady_loads(steps, capacity), (seed, capacity))
            diag = trace.diagnostics()
            self.assertEqual((diag['misaligned'], diag['fallbacks'], diag['calls_replayed']), (0, 0, len(calls)))
            self.assertGreater(scheduler.metrics['belady_lookup_calls'], 0)

    def test_misalignment_is_counted_and_the_request_still_finishes(self):
        calls = make_calls(4, forwards=3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 't.jsonl'
            write_trace(path, calls)
            changed = [dict(c) for c in calls]
            changed[60] = dict(l=changed[60]['l'], rows=[[(e + 1) % EXPERTS for e in r] for r in changed[60]['rows']])
            cache, scheduler, trace = run(path, changed, 64)
        self.assertGreaterEqual(trace.diagnostics()['misaligned'], 1)
        self.assertFalse(trace.valid)
        self.assertGreater(scheduler.metrics['belady_fallback_calls'], 0)

    def test_no_evictable_resident_is_not_a_trace_failure(self):
        # Every resident protected by a planned prefetch: the default rule skips the prefetch (None); the trace must stay valid.
        from types import SimpleNamespace
        from residency.future_belady import NO_CANDIDATE
        calls = make_calls(5, forwards=2)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 't.jsonl'
            write_trace(path, calls)
            trace = FullForwardTrace(path, 'replay').prepare(64)
            trace.reset()
            trace.layer(calls[0]['l'], calls[0]['rows'])
            cache = SimpleNamespace(resident_mask=__import__('numpy').zeros(LAYERS * EXPERTS, dtype=bool), recency={})
            residents = [(0, 1), (0, 2), (3, 4)]
            for l, e in residents:
                cache.resident_mask[l * EXPERTS + e] = True
            scheduler = SimpleNamespace(cache=cache, locked=set(), protected=set(residents), belady_group_index=0)
            self.assertIs(trace.victim(scheduler, mandatory=False), NO_CANDIDATE)
            self.assertIn(trace.victim(scheduler, mandatory=True), residents)   # demand misses may take protected residents
            self.assertTrue(trace.valid)

    def test_recording_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 't.jsonl'
            FullForwardTrace(path, 'record').close()
            with self.assertRaises(FileExistsError):
                FullForwardTrace(path, 'record')


if __name__ == '__main__':
    unittest.main()
