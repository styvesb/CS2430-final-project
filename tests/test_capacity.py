"""CPU capacity configuration, ownership and cross-layer execution checks."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
from residency.capacity import cache_allocation
from residency.cache import TorchExpertStore,ExpertCache
from residency.vllm_storage import CachedExecution
from residency.measurement import audit_accounting
from residency.load_tracking import LoadTracker


class CapacityTests(unittest.TestCase):
    def weights(self):
        return {(l,e):(torch.full((3,),float(l*128+e)),torch.zeros(2))
                for l in range(2) for e in range(128)}

    def test_default_and_supported_slots_use_actual_size(self):
        weights=self.weights()
        self.assertEqual(cache_allocation(weights),(8,160,20))
        for n in (8,16,32,64):
            with self.subTest(slots=n):
                self.assertEqual(cache_allocation(weights,slots=str(n)),(n,n*20,20))
                store=TorchExpertStore(weights,n*20,device='cpu')
                self.assertEqual(store.capacity,n)
                self.assertEqual(sum(b.numel()*b.element_size() for b in store.buffers),n*20)

    def test_invalid_or_unaffordable_capacity_rejected(self):
        for n in ('0','4','12','128','16.0',True):
            with self.subTest(slots=n),self.assertRaises(ValueError):cache_allocation(self.weights(),slots=n)
        with self.assertRaises(ValueError):cache_allocation(self.weights(),100,slots='8')
        with self.assertRaises(ValueError):cache_allocation({(0,0):(torch.ones(1),)},slots='8')

    def test_legacy_byte_limit_floors_without_exceeding_budget(self):
        self.assertEqual(cache_allocation(self.weights(),163),(8,160,20))
        with self.assertRaises(ValueError):cache_allocation(self.weights(),159)

    def test_multiple_layers_mapping_eviction_and_peak_occupancy(self):
        for n in (8,16,32,64):
            with self.subTest(slots=n):
                cache=ExpertCache(TorchExpertStore(self.weights(),n*20,device='cpu'))
                ptrs=[b.data_ptr() for b in cache.store.buffers]
                keys=[(i%2,i//2) for i in range(n+1)]
                for key in keys[:n]:cache.admit(key,kind='mandatory')
                self.assertEqual(cache.peak_occupancy,n)
                self.assertEqual({l for l,_ in cache.resident},{0,1})
                cache.admit(keys[-1],keys[0],kind='mandatory')
                self.assertNotIn(keys[0],cache.resident)
                self.assertEqual(cache.evictions,1)
                self.assertEqual(len(set(cache.resident.values())),n)
                for key,slot in cache.resident.items():
                    self.assertEqual(cache.store.buffers[0][slot,0].item(),key[0]*128+key[1])
                self.assertEqual(ptrs,[b.data_ptr() for b in cache.store.buffers])

    def test_grouped_execution_and_accounting_at_all_capacities(self):
        def kernel(x,buffers,weights,ids):
            return x+(buffers[0][ids,0]*weights).sum(dim=1,keepdim=True)
        ids=torch.arange(24).reshape(3,8);routing=torch.full((3,8),1/8)
        for n in (8,16,32,64):
            with self.subTest(slots=n):
                store=TorchExpertStore(self.weights(),n*20,device='cpu')
                with patch('residency.vllm_storage.create_expert_store',return_value=store):
                    e=CachedExecution(object(),n*20)
                e.configure_guidance(True)
                with patch('residency.execution.vllm_unquantized_kernel',side_effect=kernel):
                    for _ in range(2):
                        e.begin_forward(np.zeros((2,128)))
                        for layer in range(2):
                            actual=e.apply(layer,torch.zeros(3,1),routing,ids)
                            self.assertTrue(torch.equal(actual,(ids.float()+layer*128).mean(dim=1,keepdim=True)))
                        e.end_forward()
                        self.assertTrue(audit_accounting(e.diagnostics(),20))
                        d=e.diagnostics()
                        self.assertEqual(d['cache_capacity'],n)
                        self.assertEqual(d['cache_allocated_bytes'],n*20)
                        self.assertLessEqual(d['occupied_slots'],d['peak_occupancy'])
                        self.assertLessEqual(d['peak_occupancy'],n)

    def test_repeated_speculation_is_counted_without_suppressing_loads(self):
        tracker=LoadTracker();tracker.begin_pass()
        for _ in range(3):
            tracker.loaded((0,0),tracker.reserve_id(),'speculative')
            tracker.evict((0,0),dict(origin='mandatory',load_id=100,key=(0,1)))
        self.assertEqual(tracker.counts['speculative_loads'],3)
        self.assertEqual(tracker.counts['repeated_speculative_admissions'],2)
        tracker.end_pass();tracker.begin_pass()
        tracker.loaded((0,0),tracker.reserve_id(),'speculative')
        self.assertEqual(tracker.counts['repeated_speculative_admissions'],2)
        tracker.reset_request();self.assertFalse(tracker.speculative_seen)
