"""CPU-only capacity manifests and failure gating."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from residency.capacity_sweep import prepare_plans,run
from residency.performance_eval import load_plan


class CapacityProtocolTests(unittest.TestCase):
    def prepare(self,root):
        with patch('residency.capacity_sweep.checkpoint_slot_bytes',return_value=9437184):
            prepare_plans(root)

    def test_versioned_manifests_and_strict_frozen_protocols(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'plans';self.prepare(root)
            for n in (8,16,32,64):
                path=root/f'slots{n}.v1.json';m=load_plan(path)
                self.assertEqual(m['cache_bytes'],n*9437184)
                self.assertEqual(m['top_k'],8)
                self.assertEqual(m['modes'],['demand','guided'])
                self.assertEqual(m['cache_states'],['cold','warm'])
                for fields in ({'cache_slots':12},{'cache_slots':True},{'top_k':2},
                               {'cache_bytes':1},{'protocol':'pilot'}):
                    if fields=={'protocol':'pilot'} and n==8:continue
                    path.write_text(json.dumps({**m,**fields}))
                    with self.assertRaises(ValueError):load_plan(path)
                path.write_text(json.dumps(m))
            m=load_plan(root/'smoke16.v1.json')
            self.assertEqual((m['cache_slots'],m['max_tokens'],m['cache_states']),(16,12,['cold']))

    def test_failed_first_child_prevents_additional_gpu_runs(self):
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'plans';self.prepare(root)
            with patch('residency.capacity_sweep.checkpoint_slot_bytes',return_value=9437184),patch(
                    'residency.capacity_sweep.subprocess.run',side_effect=subprocess.CalledProcessError(1,'smoke')) as child:
                with self.assertRaises(subprocess.CalledProcessError):run(root,Path(tmp)/'out')
                self.assertEqual(child.call_count,1)
                self.assertIn('--smoke',child.call_args[0][0])

    def test_changed_hash_rejected_before_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'plans';self.prepare(root)
            with (root/'slots64.v1.json').open('a') as stream:stream.write(' ')
            with patch('residency.capacity_sweep.checkpoint_slot_bytes',return_value=9437184),patch(
                    'residency.capacity_sweep.subprocess.run') as child:
                with self.assertRaisesRegex(ValueError,'hash changed'):run(root,Path(tmp)/'out')
                child.assert_not_called()
