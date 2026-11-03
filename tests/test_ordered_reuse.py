"""CPU ordering and bounds for a successor behind a retiring slot generation."""
import unittest
from residency.transfer_lifecycle import (
    Attribution, TransferLifecycle, ManualEvent, State, StaleLoad, WouldBlock,
)


class OrderedReuseTests(unittest.TestCase):
    def setUp(self):
        self.life=TransferLifecycle(1,max_readers=2)
        self.owner=Attribution('reuse',1,1)
        self.a=self.life.reserve((0,0),'speculative',self.owner)
        e=ManualEvent();self.life.submit(self.a,e);e.complete();self.life.poll()
        reader=self.life.acquire(self.a)
        self.read=ManualEvent();self.life.release(self.a,reader,self.read)
        self.life.evict(self.a)

    def replace(self):
        self.waits=[]
        return self.life.reserve_ordered((1,1),'mandatory',self.owner,self.a,self.waits.extend)

    def test_replacement_uses_same_slot_and_established_reader(self):
        b=self.replace()
        self.assertEqual(b.slot,self.a.slot)
        self.assertGreater(b.generation,self.a.generation)
        self.assertEqual(self.waits,[self.read])
        with self.assertRaises(StaleLoad):self.life.acquire(self.a)
        self.assertEqual(self.life.snapshot()['retained_predecessors'],1)
        self.assertEqual(self.life.snapshot()['metadata_records'],2)

    def test_successor_completion_cannot_bypass_predecessor(self):
        b=self.replace();done=ManualEvent();self.life.submit(b,done)
        done.complete();self.life.poll()
        self.assertEqual(self.life.state(b),State.LOADING)
        self.read.complete();self.life.poll()
        self.assertEqual(self.life.state(b),State.READY)
        self.assertEqual(self.life.snapshot()['retained_predecessors'],0)
        self.assertEqual(self.life.counts['completed'],2)

    def test_only_one_successor_and_no_unbounded_queue(self):
        b=self.replace();done=ManualEvent();self.life.submit(b,done)
        self.life.evict(b)
        with self.assertRaises(WouldBlock):
            self.life.reserve_ordered((2,2),'mandatory',self.owner,b,lambda e:None)
        self.assertEqual(self.life.snapshot()['metadata_records'],2)
        self.read.complete();done.complete();self.life.poll()
        self.assertEqual(self.life.snapshot()['occupied'],0)

    def test_abort_preserves_pending_both_generations(self):
        b=self.replace();done=ManualEvent();self.life.submit(b,done)
        self.assertFalse(self.life.abort())
        self.assertEqual(self.life.snapshot()['pending'],1)
        self.assertEqual(self.life.snapshot()['readers'],1)
        self.read.complete();done.complete()
        self.assertTrue(self.life.abort())
        self.assertEqual(self.life.snapshot()['metadata_records'],0)

    def test_unsubmitted_successor_canceled_after_retirement(self):
        self.replace()
        self.assertFalse(self.life.reset())
        self.assertEqual(self.life.snapshot()['unsubmitted'],1)
        self.read.complete();self.assertTrue(self.life.reset())
        self.assertEqual(self.life.counts['canceled_before_submit'],1)

    def test_failed_wait_does_not_reserve_successor(self):
        def fail(events):raise RuntimeError('wait failed')
        with self.assertRaises(RuntimeError):
            self.life.reserve_ordered((1,1),'mandatory',self.owner,self.a,fail)
        self.assertEqual(self.life.state(self.a),State.RETIRING)
        self.assertEqual(self.life.counts['reserved'],1)

    def test_pending_write_dependency_retained(self):
        life=TransferLifecycle(1)
        a=life.reserve((0,0),'speculative',self.owner)
        write=ManualEvent();life.submit(a,write);life.evict(a)
        waits=[]
        b=life.reserve_ordered((1,1),'mandatory',self.owner,a,waits.extend)
        self.assertEqual(waits,[write])
        ready=ManualEvent();life.submit(b,ready)
        self.assertEqual(life.snapshot()['pending'],2)
        write.complete();ready.complete();life.poll()
        self.assertEqual(life.state(b),State.READY)

    def test_duplicate_preserves_identity_and_origin(self):
        b=self.replace()
        again=self.life.reserve_ordered(b.key,'speculative',Attribution('new',2,2),
                                        self.a,lambda events:None)
        self.assertIs(again,b)
        self.assertEqual(b.origin,'mandatory')
        self.assertEqual(self.life.counts['reserved'],2)
