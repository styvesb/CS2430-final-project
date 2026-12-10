import unittest
import numpy as np
import torch
from residency.cache import TorchExpertStore,ExpertCache
from residency.scheduler import ResidencyScheduler
from residency.live_predictors import LiveObserver,CorrectnessAudit,valid_decisions,copy_ready


class LivePredictorTests(unittest.TestCase):
    def test_early_prefetch_leaves_native_pass_inactive_and_budget_bounded(self):
        weights={(l,e):(torch.tensor([float(l*16+e)]),) for l in range(3) for e in range(16)}
        cache=ExpertCache(TorchExpertStore(weights,32,device='cpu'))
        scheduler=ResidencyScheduler(cache,layers=3,experts=16,predicted_per_layer=8,lookahead=2)
        scores=np.tile(np.arange(16,dtype=np.float32),(3,1))
        scheduler.prefetch_before_pass(scores)
        self.assertFalse(scheduler.active)
        self.assertFalse(cache.tracker.pass_active)
        self.assertLessEqual(cache.peak_occupancy,8)
        self.assertGreater(scheduler.metrics['speculative_loads'],0)
        scheduler.begin_pass(scores)
        for layer in range(3):
            scheduler.prepare_layer(layer)
            # Wrong early predictions still fetch the complete native demand.
            slots=scheduler.ensure_experts(layer,list(range(8)))
            self.assertEqual(set(slots),set(range(8)))
            scheduler.finish_layer(layer)
        scheduler.end_pass()
        self.assertFalse(scheduler.active)
        self.assertEqual(cache.tracker.counts['completed_passes'],1)

    def test_early_prefetch_rejects_active_and_bad_scores(self):
        weights={(0,e):(torch.ones(1),) for e in range(16)}
        cache=ExpertCache(TorchExpertStore(weights,32,device='cpu'))
        scheduler=ResidencyScheduler(cache,layers=1,experts=16)
        with self.assertRaises(ValueError):scheduler.prefetch_before_pass(np.zeros((2,16)))
        scheduler.begin_pass()
        with self.assertRaises(RuntimeError):scheduler.prefetch_before_pass(np.zeros((1,16)))
        scheduler.abort_pass()

    def test_route_and_acceptance_audit_is_deterministic(self):
        a,b=CorrectnessAudit(),CorrectnessAudit()
        for x in (a,b):
            x.routes(0,[[1,2,3,4,5,6,7,8]])
            x.accept([2],[1],[[4,5,-1]])
        self.assertEqual(a.snapshot(),b.snapshot())
        b.routes(1,[[2]])
        self.assertNotEqual(a.snapshot()['native_routes_sha256'],b.snapshot()['native_routes_sha256'])

    def test_identity_mismatch_falls_back(self):
        observer=LiveObserver('p1',{},None)
        observer.pending=({'sequence':1},np.zeros((48,128),np.float32))
        self.assertIsNone(observer.consume({'sequence':2}))
        self.assertIsNone(observer.pending)
        self.assertEqual(observer.rejected['missing_or_mismatched'],1)

    def test_sampler_padding_is_preserved_but_not_compared(self):
        a,b=CorrectnessAudit(),CorrectnessAudit()
        a.accept([2],[2],[[10,0,0]])
        b.accept([2],[2],[[10,100,200]])
        self.assertEqual(valid_decisions(a.accepted),valid_decisions(b.accepted))
        self.assertNotEqual(a.accepted[0]['sampled_raw'],b.accepted[0]['sampled_raw'])
        b.accepted[0]['sampled'][0][0]=11
        self.assertNotEqual(valid_decisions(a.accepted),valid_decisions(b.accepted))

    def test_completed_slot_remains_ready_after_event_is_cleared(self):
        from types import SimpleNamespace
        from residency.transfer_lifecycle import State,ManualEvent
        self.assertTrue(copy_ready(SimpleNamespace(state=State.READY,event=None)))
        event=ManualEvent()
        slot=SimpleNamespace(state=State.LOADING,event=event)
        self.assertFalse(copy_ready(slot))
        event.complete()
        self.assertTrue(copy_ready(slot))


if __name__=='__main__':unittest.main()
