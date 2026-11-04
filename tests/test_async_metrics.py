import unittest
from types import SimpleNamespace
from residency.async_metrics import AsyncMetrics
from residency.transfer_lifecycle import LoadIdentity,Attribution

class Event:
    def __init__(self,done=True):self.done=done
    def query(self):return self.done
    def elapsed_time(self,other):return .01

class AsyncMetricTests(unittest.TestCase):
    def test_join_completion_origin_and_fifo(self):
        b=SimpleNamespace(store=SimpleNamespace(capacity=2,slot_bytes=8),transfer_stream=None)
        m=AsyncMetrics(b);m.event=lambda stream:Event()
        h=LoadIdentity((0,0),0,1,1,'speculative',Attribution('a',1,1))
        record=m.start();m.submitted(h,record);m.mark('copy_begin');m.mark('copy_end')
        done=Event(False);m.end(done)
        m.demand(h,False);m.demand(h,False)
        self.assertEqual(m.counts['speculative_first_demand_pending'],1)
        self.assertEqual(m.counts['speculative_submitted'],1)
        self.assertEqual(m.start()['spec_ahead'],1)
        done.done=True;m.collect()
        self.assertEqual(m.counts['speculative_completed'],1)
        self.assertEqual(m.snapshot()['outstanding'],0)
        m.evict(h);m.collect();self.assertEqual(m.records,{})

    def test_unused_and_wait_resolution(self):
        b=SimpleNamespace(store=SimpleNamespace(capacity=1,slot_bytes=8),transfer_stream=None,compute_stream=None)
        m=AsyncMetrics(b);m.event=lambda stream:Event()
        h=LoadIdentity((0,0),0,1,1,'speculative',Attribution('a',1,1))
        r=m.start();m.submitted(h,r);m.mark('copy_begin');m.mark('copy_end');m.end(Event())
        m.evict(h);m.collect()
        self.assertEqual(m.counts['speculative_evicted_never_used'],1)
        m.after_wait(m.before_wait());m.collect()
        self.assertGreater(m.gpu_ns['compute_ready_wait_bracket'],0)

    def test_fifo_backlog_is_not_a_duplicate_transfer(self):
        b=SimpleNamespace(store=SimpleNamespace(capacity=2,slot_bytes=8),transfer_stream=None)
        m=AsyncMetrics(b);m.event=lambda stream:Event()
        for load_id,origin in ((1,'speculative'),(2,'mandatory')):
            h=LoadIdentity((0,load_id),load_id-1,1,load_id,origin,Attribution('a',1,1))
            record=m.start();m.submitted(h,record);m.mark('copy_begin');m.mark('copy_end');m.end(Event(False))
        self.assertEqual(m.counts['mandatory_behind_speculative'],1)
        self.assertEqual(m.counts['speculative_bytes_ahead_sum'],8)
        self.assertEqual(m.counts['peak_pending'],2)
        self.assertEqual(m.counts['peak_pending_bytes'],16)
        self.assertEqual(m.snapshot()['outstanding'],2)

    def test_pass_history_is_bounded(self):
        b=SimpleNamespace(store=SimpleNamespace(capacity=1,slot_bytes=8))
        m=AsyncMetrics(b)
        for pass_id in range(130):m.pass_boundary(pass_id,'end')
        self.assertEqual(len(m.snapshot()['pass_samples']),128)
        self.assertEqual(m.counts['pass_samples_dropped'],2)

    def test_duplicate_request_creates_no_queued_marker(self):
        b=SimpleNamespace(store=SimpleNamespace(capacity=1,slot_bytes=8))
        m=AsyncMetrics(b)
        def forbidden(stream):raise AssertionError('Duplicate must not queue a CUDA marker')
        m.event=forbidden
        for _ in range(1000):self.assertIsNone(m.start(duplicate=True))
        self.assertEqual(m.counts['duplicate_requests'],1000)
        self.assertEqual(m.records,{})
