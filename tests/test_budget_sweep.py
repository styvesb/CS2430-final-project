"""CPU protocol guards and between-request budget configuration."""
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest
from unittest.mock import patch
from residency.budget_sweep import prepare_plans,run
from residency.performance_eval import load_plan,MeasurementWorker


class BudgetSweepTests(unittest.TestCase):
    def test_separate_manifests_and_fixed_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            plans=Path(tmp)/'plans';prepare_plans(plans)
            self.assertEqual(len(json.loads((plans/'index.json').read_text())),6)
            for k in (0,2,4,6,8):
                m=load_plan(plans/f'k{k}.v1.json')
                self.assertEqual(m['top_k'],k)
                self.assertEqual(m['modes'],['guided'])
                self.assertEqual(m['cache_states'],['cold','warm'])
                self.assertEqual(m['max_tokens'],24)
                self.assertEqual(m['cache_bytes'],75497472)
            self.assertEqual(load_plan(plans/'smoke.v1.json')['max_tokens'],12)

    def test_budget_protocol_does_not_relax_old_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            plans=Path(tmp)/'plans';prepare_plans(plans)
            path=plans/'k2.v1.json';data=json.loads(path.read_text())
            for change in ({'top_k':3},{'top_k':True},{'cache_bytes':1},{'protocol':'pilot'},
                           {'prompts':[{**data['prompts'][0],'split':'test'}]}):
                path.write_text(json.dumps({**data,**change}))
                with self.assertRaises(ValueError):load_plan(path)

    def test_changed_plan_hash_rejected_before_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            plans=Path(tmp)/'plans';prepare_plans(plans)
            with (plans/'k2.v1.json').open('a') as stream:stream.write(' ')
            with patch('residency.budget_sweep.evaluate') as evaluate:
                with self.assertRaisesRegex(ValueError,'hash changed'):run(plans,Path(tmp)/'out')
                evaluate.assert_not_called()

    def test_failed_smoke_does_not_start_sweep(self):
        with tempfile.TemporaryDirectory() as tmp:
            plans=Path(tmp)/'plans';prepare_plans(plans)
            with patch.dict(os.environ),patch('residency.budget_sweep.evaluate',side_effect=RuntimeError('smoke failed')) as evaluate:
                with self.assertRaisesRegex(RuntimeError,'smoke failed'):run(plans,Path(tmp)/'out')
                self.assertEqual(evaluate.call_count,1)

    def test_worker_budget_changes_only_outside_pass(self):
        e=NS(scheduler=NS(active=False),guided=True,store=NS(allocated_bytes=75497472,buffers=[]))
        e.configure_guidance=lambda enabled:None
        worker=NS(model_runner=NS(get_model=lambda:NS(_residency_execution=e)))
        with patch.dict(os.environ):
            d=MeasurementWorker.set_prefetch_budget(worker,2)
            self.assertEqual(e.prefetch_budget,2)
            self.assertEqual(d['environment'],'2')
            e.scheduler.active=True
            with self.assertRaises(RuntimeError):MeasurementWorker.set_prefetch_budget(worker,4)
            self.assertEqual(e.prefetch_budget,2)
            for invalid in (True,3,10):
                with self.assertRaises(ValueError):MeasurementWorker.set_prefetch_budget(worker,invalid)
