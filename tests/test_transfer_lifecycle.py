"""Deterministic CPU events; no CUDA initialization or worker loading."""
import unittest
from dataclasses import FrozenInstanceError

from residency.transfer_lifecycle import (
    Attribution, LifecycleError, ManualEvent, State, StaleLoad,
    TransferLifecycle, WouldBlock,
)


class TransferLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.life = TransferLifecycle(1)
        self.owner = Attribution('request', 1, 1)

    def reserve(self, key=(0, 0), origin='speculative'):
        return self.life.reserve(key, origin, self.owner)

    def ready(self, key=(0, 0)):
        handle = self.reserve(key)
        event = ManualEvent()
        self.life.submit(handle, event)
        event.complete()
        self.life.poll()
        return handle

    def audit(self, life=None):
        s = (life or self.life).snapshot()
        c = s['counts']
        self.assertEqual(c.get('submitted', 0), c.get('completed', 0) + c.get('failed', 0) + s['pending'])
        self.assertEqual(c.get('reserved', 0), c.get('completed', 0) + c.get('failed', 0)
                         + c.get('canceled_before_submit', 0) + s['pending'] + s['unsubmitted'])
        self.assertEqual(c.get('acquired', 0), c.get('readers_completed', 0) + s['readers'])

    def test_reservation_is_not_ready(self):
        h = self.reserve()
        self.assertEqual(self.life.state(h), State.LOADING)
        with self.assertRaises(WouldBlock): self.life.acquire(h)
        self.assertEqual(self.life.snapshot()['occupied'], 1)
        self.audit()

    def test_demand_joins_speculative_load(self):
        h = self.reserve()
        self.assertEqual(self.life.demand(h.key), h)
        self.assertEqual(h.origin, 'speculative')
        self.assertEqual(self.life.counts['in_flight_hits'], 1)
        with self.assertRaises(FrozenInstanceError): h.origin = 'mandatory'
        self.audit()

    def test_duplicate_reservation_and_submission(self):
        h = self.reserve()
        self.assertEqual(self.reserve(origin='mandatory'), h)
        self.life.submit(h, ManualEvent())
        with self.assertRaises(LifecycleError): self.life.submit(h, ManualEvent())
        self.assertEqual(self.life.counts['reserved'], 1)
        self.audit()

    def test_out_of_order_completion(self):
        life = TransferLifecycle(2)
        handles = [life.reserve((0, i), 'mandatory', self.owner) for i in range(2)]
        events = [ManualEvent(), ManualEvent()]
        for h, e in zip(handles, events): life.submit(h, e)
        events[1].complete(); life.poll()
        self.assertEqual(life.state(handles[0]), State.LOADING)
        self.assertEqual(life.state(handles[1]), State.READY)
        events[0].complete(); life.poll()
        self.audit(life)

    def test_stale_generation_cannot_modify_reused_slot(self):
        old = self.ready()
        self.life.evict(old)
        new = self.ready((1, 0))
        self.assertGreater(new.generation, old.generation)
        self.assertGreater(new.load_id, old.load_id)
        with self.assertRaises(StaleLoad): self.life.evict(old)
        with self.assertRaises(StaleLoad): self.life.submit(old, ManualEvent())
        self.assertEqual(self.life.state(new), State.READY)

    def test_partial_transfer_failure(self):
        h = self.reserve(); e = ManualEvent(); self.life.submit(h, e)
        e.complete('second projection failed'); self.life.poll()
        self.assertEqual(self.life.resident, {})
        self.assertEqual(self.life.snapshot()['occupied'], 0)
        with self.assertRaises(StaleLoad): self.life.acquire(h)
        self.audit()

    def test_reader_blocks_overwrite_after_logical_eviction(self):
        h = self.ready(); reader = self.life.acquire(h)
        with self.assertRaises(WouldBlock): self.life.evict(h)
        e = ManualEvent(); self.life.release(h, reader, e)
        self.life.evict(h)
        self.assertEqual(self.life.state(h), State.RETIRING)
        self.assertEqual(self.life.resident, {})
        with self.assertRaises(WouldBlock): self.reserve((1, 0))
        e.complete(); self.life.poll()
        new = self.reserve((1, 0))
        self.assertEqual(new.slot, h.slot)
        self.audit()

    def test_retiring_transfer_must_finish_before_reuse(self):
        h = self.reserve(); e = ManualEvent(); self.life.submit(h, e)
        self.life.evict(h)
        with self.assertRaises(WouldBlock): self.reserve((1, 0))
        e.complete(); self.life.poll()
        self.reserve((1, 0))
        self.audit()

    def test_full_cache_requires_explicit_victim(self):
        h = self.ready()
        with self.assertRaises(WouldBlock): self.reserve((1, 0))
        new = self.life.reserve((1, 0), 'mandatory', self.owner, victim=h)
        self.assertEqual(new.slot, h.slot)
        self.audit()

    def test_abort_preserves_pending_accounting_and_request_reuse(self):
        h = self.reserve(); e = ManualEvent(); self.life.submit(h, e)
        self.assertFalse(self.life.abort())
        self.audit()
        with self.assertRaises(LifecycleError): self.reserve((1, 0))
        e.complete(); self.assertTrue(self.life.abort())
        new = self.life.reserve((0, 0), 'mandatory', Attribution('request', 2, 1))
        self.assertNotEqual(new.attribution, h.attribution)
        self.assertGreater(new.load_id, h.load_id)
        self.audit()

    def test_warm_and_cold_reset(self):
        h = self.ready()
        self.assertTrue(self.life.reset(warm=True))
        self.assertEqual(self.life.demand(h.key), h)
        self.assertTrue(self.life.reset())
        self.assertEqual(self.life.resident, {})
        self.audit()

    def test_reset_waits_for_released_readers(self):
        h = self.ready(); reader = self.life.acquire(h); e = ManualEvent()
        self.life.release(h, reader, e)
        self.assertFalse(self.life.reset(warm=True))
        with self.assertRaises(LifecycleError): self.life.close()
        e.complete(); self.assertTrue(self.life.reset(warm=True))
        self.audit()

    def test_mode_switch_and_close(self):
        h = self.reserve(); e = ManualEvent(); self.life.submit(h, e)
        self.assertFalse(self.life.switch_mode())
        e.complete(); self.assertTrue(self.life.switch_mode())
        self.assertEqual(self.life.state(h), State.READY)
        self.assertTrue(self.life.close())
        self.assertTrue(self.life.close())
        with self.assertRaises(LifecycleError): self.reserve()
        self.audit()

    def test_unsubmitted_abort_cancellation(self):
        self.reserve(); self.assertTrue(self.life.abort())
        self.assertEqual(self.life.counts['canceled_before_submit'], 1)
        self.audit()

    def test_reader_bounds_and_invalid_transitions(self):
        h = self.ready(); reader = self.life.acquire(h)
        with self.assertRaises(WouldBlock): self.life.acquire(h)
        with self.assertRaises(LifecycleError): self.life.submit(h, ManualEvent())
        e = ManualEvent(); self.life.release(h, reader, e)
        with self.assertRaises(LifecycleError): self.life.release(h, reader, e)
        e.complete(); self.life.poll()
        self.life.acquire(h)
        self.audit()

    def test_metadata_bounded_over_many_passes(self):
        for i in range(500):
            h = self.ready((i, 0)); self.life.evict(h)
        self.assertEqual(len(self.life._slots), 1)
        self.assertEqual(len(self.life.resident), 0)
        self.assertLess(len(self.life.counts), 20)
        self.audit()

    def test_synchronous_store_regression(self):
        import torch
        from residency.cache import TorchExpertStore, ExpertCache
        weights = {(l, e): (torch.tensor([l * 10 + e]),) for l in range(2) for e in range(2)}
        old = ExpertCache(TorchExpertStore(weights, 8, device='cpu'))
        store = TorchExpertStore(weights, 8, device='cpu')
        for key in weights:
            victim = next(iter(old.resident)) if old.resident else None
            expected = old.admit(key, victim, kind='mandatory')
            prior = next(iter(self.life.resident.values()), None)
            h = self.life.reserve(key, 'mandatory', self.owner, victim=prior)
            self.life.load_synchronously(store, h)
            torch.testing.assert_close(old.store.buffers[0], store.buffers[0])
            self.assertEqual(expected, h.slot)
            self.assertEqual(self.life.state(h), State.READY)
        self.audit()

    def test_invalid_events_do_not_mutate_state(self):
        h = self.reserve()
        with self.assertRaises(LifecycleError): self.life.submit(h, None)
        self.assertEqual(self.life.counts['submitted'], 0)
        e = ManualEvent(); self.life.submit(h, e); e.complete(); self.life.poll()
        reader = self.life.acquire(h)
        with self.assertRaises(LifecycleError): self.life.release(h, reader, None)
        with self.assertRaises(WouldBlock): self.life.evict(h)
        self.audit()

    def test_reader_error_retains_storage(self):
        h = self.ready(); reader = self.life.acquire(h); e = ManualEvent()
        self.life.release(h, reader, e)
        e.complete('device reader failed')
        with self.assertRaises(LifecycleError): self.life.poll()
        self.assertEqual(self.life.snapshot()['readers'], 1)
        self.assertEqual(self.life.snapshot()['occupied'], 1)

    def test_mixed_layers_capacity_and_accounting(self):
        for capacity in (8, 16, 32, 64):
            life = TransferLifecycle(capacity)
            events = []
            for i in range(capacity):
                h = life.reserve((i % 4, i), 'speculative', self.owner)
                e = ManualEvent(); life.submit(h, e); events.append(e)
            with self.assertRaises(WouldBlock):
                life.reserve((48, 0), 'mandatory', self.owner)
            self.assertEqual(life.snapshot()['occupied'], capacity)
            for e in reversed(events):
                e.complete(); life.poll(); self.audit(life)
            self.assertTrue(life.reset())
            self.audit(life)

    def test_synchronous_failure_accounted(self):
        class FailingStore:
            def load(self, key, slot): raise ValueError('partial copy')
        h = self.reserve()
        with self.assertRaises(ValueError): self.life.load_synchronously(FailingStore(), h)
        self.assertEqual(self.life.counts['failed'], 1)
        self.audit()


if __name__ == '__main__':
    unittest.main()
