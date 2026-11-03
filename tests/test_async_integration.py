"""Actual scheduler/cache/grouping bridge with a CPU transfer simulator."""
import unittest
import numpy as np
import torch
from residency.cache import TorchExpertStore,ExpertCache
from residency.scheduler import ResidencyScheduler
from residency.cuda_transfer import TransferBackend
from residency.execution import execute_routed
from residency.measurement import audit_accounting

class CPUBackend(TransferBackend):
    def load(self,key,origin,attribution,*,victim=None,retiring=None):
        if retiring is None:return super().load(key,origin,attribution,victim=victim)
        h=self.lifecycle.reserve_ordered(key,origin,attribution,retiring,lambda events:None)
        self.lifecycle.load_synchronously(self.store,h)
        return h

class AsyncIntegrationTests(unittest.TestCase):
    def fixture(self):
        weights={(l,e):(torch.tensor([float(l*16+e)]),) for l in range(3) for e in range(16)}
        store=TorchExpertStore(weights,32,device='cpu')
        backend=CPUBackend(store,'sync')
        cache=ExpertCache(store,transfer_backend=backend)
        scheduler=ResidencyScheduler(cache,layers=3,experts=16,predicted_per_layer=8)
        return store,backend,cache,scheduler

    def test_multiple_passes_wrong_predictions_and_grouped_execution(self):
        store,backend,cache,scheduler=self.fixture()
        pointers=[b.data_ptr() for b in store.buffers]
        def kernel(x,buffers,weights,ids):return x+(buffers[0][ids,0]*weights).sum(1,keepdim=True)
        ids=torch.arange(16).reshape(2,8);routing=torch.ones(2,8)/8
        for guided in (False,True,True,False):
            scheduler.begin_pass(np.tile(np.arange(16),(3,1)) if guided else None)
            for layer in range(3):
                out=execute_routed(scheduler,layer,torch.zeros(2,1),routing,ids,kernel)
                self.assertTrue(torch.equal(out,ids.float().mean(1,keepdim=True)+layer*16))
            scheduler.end_pass()
            cache.drain_transfers()
            self.assertFalse(scheduler.active)
            self.assertLessEqual(len(cache.resident),8)
            self.assertEqual(pointers,[b.data_ptr() for b in store.buffers])
            self.assertEqual(backend.lifecycle.snapshot()['pending'],0)
        self.assertEqual(cache.loads,scheduler.metrics['mandatory_loads']+scheduler.metrics['speculative_loads'])
        self.assertGreater(cache.evictions,0)

    def test_group_failure_and_cold_reset(self):
        store,backend,cache,scheduler=self.fixture()
        scheduler.begin_pass(None)
        def fail(*args):raise ValueError('kernel')
        with self.assertRaises(ValueError):execute_routed(scheduler,0,torch.zeros(1,1),
            torch.ones(1,8)/8,torch.arange(8).reshape(1,8),fail)
        self.assertFalse(scheduler.active)
        self.assertEqual(cache.readers,{})
        cache.drain_transfers(cold=True)
        self.assertEqual(cache.resident,{})
        self.assertEqual(backend.lifecycle.snapshot()['metadata_records'],0)

    def test_repeated_ensure_does_not_lose_reader_ownership(self):
        store,backend,cache,scheduler=self.fixture()
        scheduler.begin_pass(None);scheduler.prepare_layer(0)
        first=scheduler.ensure_experts(0,list(range(8)))
        again=scheduler.ensure_experts(0,list(range(8)))
        self.assertEqual(first,again)
        self.assertEqual(backend.lifecycle.counts['acquired'],8)
        scheduler.abort_pass()
        self.assertEqual(backend.lifecycle.snapshot()['readers'],0)

    def test_busy_selected_predecessor_skips_speculation_and_makes_demand_progress(self):
        from residency.transfer_lifecycle import Attribution,ManualEvent,WouldBlock
        store,backend,cache,scheduler=self.fixture()
        class RecordedEvent(ManualEvent):
            recorded=True
            def __init__(self):super().__init__();self.event=self;self.waits=0
            def synchronize(self):self.waits+=1;self.complete()
        life=backend.lifecycle;owner=Attribution('busy',1,1)
        a=life.reserve((0,0),'mandatory',owner);life.load_synchronously(store,a)
        reader=life.acquire(a);event=RecordedEvent();life.release(a,reader,event)
        life.evict(a,reap=False)
        b=life.reserve_ordered((0,1),'mandatory',owner,a,lambda events:None)
        life.load_synchronously(store,b)
        with self.assertRaises(WouldBlock):backend.make_reusable(b,speculative=True)
        self.assertEqual(event.waits,0)
        backend.make_reusable(b,speculative=False)
        self.assertEqual(event.waits,1)
        self.assertIs(life.resident[(0,1)],b)
        self.assertEqual(life.snapshot()['retained_predecessors'],0)
