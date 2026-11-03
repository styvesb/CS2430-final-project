"""CPU guided ownership and mandatory correctness under deliberately wrong ranks."""
import unittest
from unittest.mock import patch,Mock
import numpy as np
import torch
from residency.cache import TorchExpertStore
from residency.vllm_storage import CachedExecution


def kernel(x,buffers,routing,ids):
    return x+(buffers[0][ids,0]*routing).sum(dim=1,keepdim=True)


class GuidedLifecycleTests(unittest.TestCase):
    def setUp(self):
        weights={(l,e):(torch.tensor([float(l*128+e)]),) for l in range(2) for e in range(128)}
        self.store=TorchExpertStore(weights,32,device='cpu')
        with patch('residency.vllm_storage.create_expert_store',return_value=self.store):
            self.execution=CachedExecution(object(),32)
        self.execution.configure_guidance(True)
        self.patch=patch('residency.execution.vllm_unquantized_kernel',side_effect=kernel)
        self.patch.start();self.addCleanup(self.patch.stop)

    def layers(self):
        ids=torch.arange(16).reshape(2,8)
        routing=torch.full((2,8),1/8)
        for layer in range(2):
            output=self.execution.apply(layer,torch.zeros(2,1),routing,ids)
            torch.testing.assert_close(output,(ids.float()+128*layer).mean(dim=1,keepdim=True))
            self.assertLessEqual(len(self.execution.cache.resident),8)

    def test_wrong_predictions_mandatory_fallback_and_accounting(self):
        scores=np.zeros((2,128));scores[:,100:108]=100
        begin=Mock(wraps=self.execution.scheduler.begin_pass)
        self.execution.scheduler.begin_pass=begin
        self.execution.begin_forward(scores)
        self.layers()
        self.assertEqual(begin.call_count,1)
        self.assertTrue(self.execution.scheduler.active)
        self.execution.end_forward()
        self.assertFalse(self.execution.scheduler.active)
        metrics=self.execution.scheduler.metrics
        self.assertGreater(metrics['speculative_loads'],0)
        self.assertGreater(metrics['mandatory_loads'],0)
        self.assertEqual(self.execution.cache.loads,metrics['speculative_loads']+metrics['mandatory_loads'])
        for kind in ('speculative','mandatory'):
            self.assertEqual(metrics[kind+'_bytes'],metrics[kind+'_loads']*self.store.slot_bytes)

    def test_missing_invalid_and_consecutive_fallbacks(self):
        for scores in (None,np.zeros((1,128)),np.full((2,128),np.nan)):
            self.execution.begin_forward(scores)
            self.layers();self.execution.end_forward()
        self.assertEqual(self.execution.lifecycle['demand_fallbacks'],3)
        self.assertEqual(self.execution.scheduler.metrics['speculative_loads'],0)

    def test_layer_cannot_initialize_guided_pass(self):
        with self.assertRaisesRegex(RuntimeError,'runner-owned'):
            self.execution.apply(0,torch.zeros(1,1),torch.ones(1,1),torch.zeros(1,1,dtype=torch.long))

    def test_reset_exception_and_mode_change(self):
        self.execution.begin_forward(None)
        with self.assertRaises(RuntimeError):self.execution.configure_guidance(False)
        self.execution.abort_forward('cancelled')
        self.assertFalse(self.execution.scheduler.locked)
        self.assertFalse(self.execution.scheduler.protected)
        self.execution.begin_forward(None)
        with self.assertRaises(RuntimeError):
            self.execution.apply(1,torch.zeros(1,1),torch.ones(1,1),torch.zeros(1,1,dtype=torch.long))
        self.assertFalse(self.execution.scheduler.active)
        self.assertEqual(self.execution.lifecycle['resets'],2)

    def test_unfinished_pass_resets_to_demand(self):
        self.execution.begin_forward(np.zeros((2,128)))
        self.execution.begin_forward(np.ones((2,128)))
        self.assertIsNone(self.execution.scheduler.scores)
        self.layers();self.execution.end_forward()

    def test_guided_identity_defers_consumption_and_rejects_stale(self):
        import test_proposal_identity as identities
        from residency.observation import RidgeObserver
        class Predictor:
            def preprocess(self,features):return features.astype(np.float32).reshape(1,4096)
            def project(self,x):return np.zeros((48,128),dtype=np.float32)
        observer=RidgeObserver(Predictor());observer.guided=True
        tracker=identities.ProposalTracker();tracker.observer=observer;tracker.start('a')
        identity=tracker.publish('a',10,[31,32]);observer.publish(identity,np.zeros((2,2048)))
        tracker.begin_step({'a':identity})
        self.assertEqual(tracker.verify('a',[9,31,32],[10,11,12]),identity)
        self.assertEqual(observer.stats['matching_verifications'],0)
        self.assertEqual(observer.consume(identity).shape,(48,128))
        self.assertIsNone(observer.consume(identity))
        identity=tracker.publish('a',13,[33,34]);observer.publish(identity,np.zeros((2,2048)))
        stale={**identity,'sequence':identity['sequence']-1}
        tracker.begin_step({'a':stale})
        self.assertIsNone(tracker.verify('a',[9,33,34],[13,14,15]))
        self.assertIsNone(observer.mailbox.pending)

    def test_kernel_failure_and_incomplete_forward_cleanup(self):
        self.execution.begin_forward(None)
        with patch('residency.execution.vllm_unquantized_kernel',side_effect=RuntimeError('kernel failed')):
            with self.assertRaisesRegex(RuntimeError,'kernel failed'):
                self.execution.apply(0,torch.zeros(1,1),torch.ones(1,8),torch.arange(8).reshape(1,8))
        self.assertFalse(self.execution.scheduler.active)
        self.assertFalse(self.execution.scheduler.locked)
        self.execution.begin_forward(None)
        with self.assertRaisesRegex(RuntimeError,'Incomplete pass'):
            self.execution.end_forward()
        self.assertFalse(self.execution.scheduler.active)
        self.assertEqual(self.execution.lifecycle['resets'],2)
