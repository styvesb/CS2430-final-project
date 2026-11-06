"""CPU-only constrained MIN selection and unchanged cache-lifetime contract."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch
from residency.belady import FutureAccessIndex, eviction_policy
from residency.cache import ExpertCache, TorchExpertStore
from residency.scheduler import ResidencyScheduler
from residency.oracle import OracleTrace
from residency.transfer_lifecycle import Attribution, TransferLifecycle, ManualEvent, State, StaleLoad


class BeladyTests(unittest.TestCase):
    def scheduler(self, policy='belady'):
        store=TorchExpertStore({(0,e):(torch.tensor([float(e)]),) for e in range(4)},8,device='cpu')
        cache=ExpertCache(store)
        for key in ((0,0),(0,1)):cache.admit(key)
        s=ResidencyScheduler(cache,layers=1,experts=4,predicted_per_layer=1,eviction_policy=policy)
        s.current=0
        s.oracle_trace=SimpleNamespace(mode='replay',active={},cursor=0,
            future_index=FutureAccessIndex([[(0,1)],[(0,0)]]))
        return s

    def test_synthetic_min_matches_optimal_miss_count(self):
        sequences=([7,0,1,2,0,3,0,4,2,3,0,3,2], [0,1,2,0,3,1,2,3], [0,0,1,2,1,0])
        for seq in sequences:
            for capacity in (1,2,3):
                @lru_cache(None)
                def optimal(i,cache):
                    if i==len(seq):return 0
                    page=seq[i]
                    if page in cache:return optimal(i+1,cache)
                    if len(cache)<capacity:return 1+optimal(i+1,tuple(sorted((*cache,page))))
                    return 1+min(optimal(i+1,tuple(sorted((set(cache)-{v})|{page}))) for v in cache)
                index=FutureAccessIndex([[(0,e)] for e in seq]);resident={};misses=0
                for epoch,page in enumerate(seq):
                    key=(0,page)
                    if key not in resident:
                        misses+=1
                        if len(resident)==capacity:resident.pop(index.victim(set(resident),epoch,resident))
                    resident[key]=epoch
                self.assertEqual(misses,optimal(0,()))

    def test_never_used_and_deterministic_lru_ties(self):
        index=FutureAccessIndex([[(0,1)],[(0,2)],[(0,1)]])
        self.assertEqual(index.next_use((0,1),1),2)
        self.assertEqual(index.next_use((0,9),0),float('inf'))
        self.assertEqual(index.victim({(0,1),(0,9)},0,{(0,1):0,(0,9):9}),(0,9))
        self.assertEqual(index.victim({(0,8),(0,9)},0,{(0,8):2,(0,9):1}),(0,9))
        with self.assertRaises(ValueError):index.next_use((0,1),4)

    def test_protected_locked_and_mandatory_override(self):
        s=self.scheduler()
        self.assertEqual(s._victim(mandatory=False),(0,0))
        s.protected={(0,0)}
        self.assertEqual(s._victim(mandatory=False),(0,1))
        self.assertEqual(s._victim(mandatory=True),(0,0))
        s.locked={(0,0)}
        self.assertEqual(s._victim(mandatory=True),(0,1))
        s.locked.add((0,1));self.assertIsNone(s._victim(mandatory=True))
        self.assertGreater(s.metrics['belady_lookup_ns'],0)
        self.assertGreater(s.metrics['belady_candidates_examined'],0)

    def test_default_and_unsupported_fallback_preserve_old_selection(self):
        standard=self.scheduler('default');fallback=self.scheduler()
        fallback.oracle_trace.active=None
        for s in (standard,fallback):
            s.selected={(0,0)};s.scores=[[10,0,0,0]]
            # _value uses two-dimensional indexing.
            import numpy as np
            s.scores=np.asarray(s.scores)
        self.assertEqual(standard._victim(mandatory=True),fallback._victim(mandatory=True))
        self.assertEqual(standard.metrics['belady_lookup_calls'],0)
        self.assertEqual(fallback.metrics['belady_fallback_calls'],1)
        fallback.oracle_trace.active={};fallback.oracle_trace.future_index=None
        with self.assertRaisesRegex(RuntimeError,'preloaded'):fallback._victim(mandatory=True)

    def test_loading_reservation_and_old_readers_keep_generation_safety(self):
        s=self.scheduler();life=TransferLifecycle(2);owner=Attribution('request',1,1)
        a=life.reserve((0,0),'mandatory',owner);done=ManualEvent();life.submit(a,done);done.complete();life.poll()
        b=life.reserve((0,1),'speculative',owner);pending=ManualEvent();life.submit(b,pending)
        reader=life.acquire(a)
        s.cache.resident={(0,0):a.slot,(0,1):b.slot}
        s.locked={(0,0)}
        before=life.snapshot()
        self.assertEqual(s._victim(mandatory=True),b.key)
        self.assertEqual(life.snapshot(),before)
        self.assertIs(life.demand(b.key),b);self.assertEqual(life.state(b),State.LOADING)
        fence=ManualEvent();life.release(a,reader,fence);s.locked.clear()
        self.assertEqual(s._victim(mandatory=True),a.key)
        life.evict(a,reap=False)
        waits=[];replacement=life.reserve_ordered((0,2),'mandatory',owner,a,waits.extend)
        self.assertIn(fence,waits);self.assertEqual(replacement.slot,a.slot)
        ready=ManualEvent();life.submit(replacement,ready);ready.complete();life.poll()
        self.assertEqual(life.state(replacement),State.LOADING)
        with self.assertRaises(StaleLoad):life.acquire(a)
        fence.complete();life.poll();self.assertEqual(life.state(replacement),State.READY)
        pending.complete();life.poll()
        self.assertLessEqual(life.snapshot()['metadata_records'],4)

    def trace(self,path):
        writer=OracleTrace(path,'record')
        for seq,start in ((1,4),(2,6)):
            identity=dict(worker='source',generation=1,request_id='req',sequence=seq,
                target_start=start,tokens=[20,21],positions=[start+1,start+2])
            writer.begin(identity,[19,20,21],[start,start+1,start+2])
            for layer in range(48):writer.layer(layer,[list(range(8))]*3)
            writer.finish()

    def test_preload_epoch_alignment_divergence_and_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'trace.jsonl';self.trace(path)
            with patch.dict('os.environ',{'VLLM_RESIDENCY_EVICTION_POLICY':'belady'}):
                trace=OracleTrace(path,'replay')
            index=trace.future_index
            self.assertEqual(index.next_use((0,0),1),48)
            self.assertEqual(index.next_use((47,0),0),47)
            self.assertEqual(index.next_use((47,0),48),95)
            identity=dict(worker='live',generation=2,request_id='different',sequence=100,
                target_start=4,tokens=[20,21],positions=[5,6])
            with patch('pathlib.Path.open',side_effect=AssertionError('Lookup disk IO')):
                trace.begin(identity,[19,20,21],[4,5,6])
                with self.assertRaises(ValueError):trace.reset()
                with self.assertRaisesRegex(ValueError,'diverged'):trace.layer(0,[[99]*8]*3)
                trace.abort();self.assertIsNone(trace.active)
                trace.reset();self.assertEqual(trace.cursor,0);self.assertIs(trace.future_index,index)
                trace.begin(identity,[19,20,21],[4,5,6])
                for layer in range(48):trace.layer(layer,[list(range(8))]*3)
                trace.finish();self.assertEqual(trace.cursor,1)
            self.assertEqual(index.next_use((0,0),trace.cursor*48),48)

    def test_complete_cpu_oracle_passes_preserve_execution_and_opportunities(self):
        from residency.execution import execute_routed
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'trace.jsonl';self.trace(path)
            results=[];advances=[]
            for policy in ('default','belady'):
                with patch.dict('os.environ',{'VLLM_RESIDENCY_EVICTION_POLICY':policy}):
                    trace=OracleTrace(path,'replay')
                weights={(l,e):(torch.tensor([float(l*128+e)]),) for l in range(48) for e in range(128)}
                store=TorchExpertStore(weights,256,device='cpu');cache=ExpertCache(store)
                scheduler=ResidencyScheduler(cache,eviction_policy=policy)
                scheduler.oracle_trace=trace;outputs=[]
                pointers=[b.data_ptr() for b in store.buffers]
                def kernel(x,buffers,routing,ids):return x+(buffers[0][ids,0]*routing).sum(1,keepdim=True)
                for seq,start in ((100,4),(101,6)):
                    identity=dict(worker='live',generation=2,request_id='new',sequence=seq,
                        target_start=start,tokens=[20,21],positions=[start+1,start+2])
                    scores=trace.begin(identity,[19,20,21],[start,start+1,start+2])
                    scheduler.begin_pass(scores)
                    for layer in range(48):
                        out=execute_routed(scheduler,layer,torch.zeros(3,1),
                            torch.ones(3,8)/8,torch.arange(8).repeat(3,1),kernel)
                        torch.testing.assert_close(out,torch.full((3,1),layer*128+3.5),rtol=0,atol=0)
                        outputs.append(out)
                    trace.finish();scheduler.end_pass()
                self.assertEqual(trace.cursor,2)
                self.assertEqual(pointers,[b.data_ptr() for b in store.buffers])
                self.assertLessEqual(cache.peak_occupancy,64)
                self.assertEqual(cache.loads,scheduler.metrics['mandatory_loads']+scheduler.metrics['speculative_loads'])
                if policy=='belady':self.assertGreater(scheduler.metrics['belady_lookup_calls'],0)
                results.append(torch.cat(outputs));advances.append(scheduler.metrics['advance_calls'])
            torch.testing.assert_close(results[0],results[1],rtol=0,atol=0)
            self.assertEqual(advances[0],advances[1])

    def test_future_index_rejects_unknown_gaps_and_request_boundaries(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'trace.jsonl';self.trace(path)
            rows=[json.loads(line) for line in path.read_text().splitlines()[1:]]
            rows[1]['source_identity']['sequence']=3
            with self.assertRaisesRegex(ValueError,'missing/unsupported'):FutureAccessIndex.from_records(rows)
            rows[1]['request']=1
            with self.assertRaisesRegex(ValueError,'one complete'):FutureAccessIndex.from_records(rows)

    def test_live_configuration_preserves_64_slots_and_k8(self):
        from residency.vllm_storage import CachedExecution
        weights={(l,e):(torch.tensor([float(e)]),) for l in range(48) for e in range(128)}
        store=TorchExpertStore(weights,256,device='cpu')
        env={'VLLM_RESIDENCY_EVICTION_POLICY':'belady','VLLM_RESIDENCY_PREFETCH_BUDGET':'8'}
        with patch.dict('os.environ',env,clear=True), patch(
                'residency.vllm_storage.create_expert_store',return_value=store):
            execution=CachedExecution(object())
            self.assertEqual(execution.scheduler.eviction_policy,'belady')
            self.assertEqual(execution.store.capacity,64)
            with patch.dict('os.environ',{'VLLM_RESIDENCY_PREFETCH_BUDGET':'4'}):
                with self.assertRaisesRegex(ValueError,'K=8'):CachedExecution(object())
        small=TorchExpertStore(weights,32,device='cpu')
        with patch.dict('os.environ',env,clear=True), patch(
                'residency.vllm_storage.create_expert_store',return_value=small):
            self.assertEqual(CachedExecution(object()).store.capacity,8)
        unsupported=TorchExpertStore(weights,64,device='cpu')
        with patch.dict('os.environ',env,clear=True), patch(
                'residency.vllm_storage.create_expert_store',return_value=unsupported):
            with self.assertRaisesRegex(ValueError,'8/64-slot'):CachedExecution(object())

    def test_configuration_is_opt_in_and_invalid_values_fail(self):
        with patch.dict('os.environ',{},clear=True):self.assertEqual(eviction_policy(),'default')
        with patch.dict('os.environ',{'VLLM_RESIDENCY_EVICTION_POLICY':'unknown'}):
            with self.assertRaises(ValueError):eviction_policy()
        with self.assertRaises(ValueError):self.scheduler('unknown')
