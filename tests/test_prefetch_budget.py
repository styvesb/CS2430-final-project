"""CPU-only speculative budget selection and mandatory top-8 correctness."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from residency.cache import TorchExpertStore
from residency.vllm_storage import CachedExecution
from residency.measurement import audit_accounting


def execution(budget=None):
    env={'VLLM_RESIDENCY_GUIDED':'1'}
    if budget is not None:env['VLLM_RESIDENCY_PREFETCH_BUDGET']=str(budget)
    weights={(l,e):(torch.tensor([float(l*128+e)]),) for l in range(2) for e in range(128)}
    store=TorchExpertStore(weights,32,device='cpu')
    with patch.dict(os.environ,env), patch('residency.vllm_storage.create_expert_store',return_value=store):
        if budget is None:
            with patch.dict(os.environ):
                os.environ.pop('VLLM_RESIDENCY_PREFETCH_BUDGET',None)
                return CachedExecution(object(),32)
        return CachedExecution(object(),32)


class PrefetchBudgetTests(unittest.TestCase):
    def test_default_and_all_supported_budgets(self):
        self.assertEqual(execution().scheduler.predicted_per_layer,8)
        for k in (0,2,4,6,8):
            with self.subTest(budget=k):
                e=execution(k)
                self.assertEqual(e.scheduler.predicted_per_layer,k)
                self.assertEqual(e.store.capacity,8)
                self.assertEqual(e.scheduler.lookahead,4)
                e.configure_guidance(False)
                self.assertEqual(e.scheduler.predicted_per_layer,0)
                e.configure_guidance(True)
                self.assertEqual(e.diagnostics()['prefetch_budget'],k)
                self.assertEqual(e.diagnostics()['active_prefetch_budget'],k)

    def test_invalid_budgets_rejected(self):
        for value in (-2,1,3,10,'invalid','2.0',''):
            with self.subTest(value=value),self.assertRaisesRegex(ValueError,'PREFETCH_BUDGET'):
                execution(value)

    def test_highest_scores_selected_within_each_layer(self):
        for k in (0,2,4,6,8):
            with self.subTest(budget=k):
                e=execution(k)
                scores=np.stack([np.arange(128),-100000*np.arange(128)])
                e.begin_forward(scores)
                expected={(0,i) for i in range(128-k,128)} | {(1,i) for i in range(k)}
                self.assertEqual(e.scheduler.selected,expected)
                self.assertLessEqual(len(e.cache.resident),8)
                e.abort_forward('test_cleanup')

    def test_ties_keep_residents_then_stable_expert_ids(self):
        for k in (2,4,6,8):
            with self.subTest(budget=k):
                e=execution(k);e.cache.admit((0,127),kind='mandatory')
                # Test selection only; this pre-seeded load is outside runtime counters.
                e.begin_forward(np.zeros((2,128)))
                self.assertEqual({key[1] for key in e.scheduler.selected if key[0]==0},
                                 {127}|set(range(k-1)))
                self.assertEqual({key[1] for key in e.scheduler.selected if key[0]==1},set(range(k)))
                e.abort_forward('test_cleanup')

    def test_wrong_predictions_preserve_all_top8_outputs_and_accounting(self):
        def kernel(x,buffers,weights,ids):
            return x+(buffers[0][ids,0]*weights).sum(dim=1,keepdim=True)
        ids=torch.tensor([list(range(8)),list(range(4,12)),list(range(16,24))])
        weights=torch.full((3,8),1/8)
        for k in (0,2,4,6,8):
            with self.subTest(budget=k):
                e=execution(k); scores=np.zeros((2,128)); scores[:,120:]=100
                with patch('residency.execution.vllm_unquantized_kernel',side_effect=kernel):
                    for _ in range(2):
                        e.begin_forward(scores)
                        for layer in range(2):
                            result=e.apply(layer,torch.zeros(3,1),weights,ids)
                            self.assertTrue(torch.equal(result,(ids.float()+layer*128).mean(dim=1,keepdim=True)))
                            self.assertLessEqual(len(e.cache.resident),8)
                            self.assertEqual(e.store.allocated_bytes,32)
                        e.end_forward()
                        self.assertTrue(audit_accounting(e.diagnostics(),4))
                self.assertGreater(e.scheduler.metrics['mandatory_loads'],0)
                if k==0:self.assertEqual(e.scheduler.metrics['speculative_loads'],0)
                else:self.assertGreater(e.scheduler.metrics['speculative_loads'],0)

    def test_budget_cannot_be_reconfigured_during_pass(self):
        e=execution(2);e.begin_forward(None)
        with self.assertRaisesRegex(RuntimeError,'during a pass'):e.configure_guidance(False)
        self.assertEqual(e.scheduler.predicted_per_layer,2)
        e.abort_forward('test_cleanup')

    def test_frozen_driver_rejects_budget_override_before_loading(self):
        from residency.performance_eval import evaluate,prepare
        with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'VLLM_RESIDENCY_PREFETCH_BUDGET':'2'}):
            prepare(Path(tmp)/'plan',pilot=True)
            with self.assertRaisesRegex(ValueError,'frozen evaluation manifest'):
                evaluate(Path(tmp)/'plan'/'manifest.json',Path(tmp)/'run')
