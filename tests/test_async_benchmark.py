import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from residency.async_benchmark import prepare,plan,analyze

class AsyncBenchmarkTests(unittest.TestCase):
    def test_manifest_uses_existing_validation_workload_and_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'plan';prepare(root);m=plan(root)
            self.assertEqual(m['base']['prompts'][0]['id'],'alpaca_002962')
            self.assertEqual(m['base']['cache_bytes'],603979776)
            self.assertEqual(m['base']['max_tokens'],24)
            self.assertEqual(len(m['orders']['async']),5)
            self.assertNotEqual(m['orders']['sync'][0],m['orders']['async'][0])
            m['repeats']=3;(root/'manifest.json').write_text(json.dumps(m))
            with self.assertRaises(AssertionError):plan(root)

    def test_statistics_keep_every_repetition_and_ratios(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for mode in ('sync','async'):
                folder=root/mode;folder.mkdir();rows=[]
                for guidance in ('demand','guided'):
                    for repeat in range(5):
                        rows.append(dict(transfer_mode=mode,guidance=guidance,repeat=repeat,
                            timing=dict(request_latency_ms=(100+repeat)*(2 if guidance=='guided' else 1),ttft_ms=5)))
                (folder/'measured.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
                (folder/'complete.json').write_text(json.dumps({'passed':True}))
            with patch('residency.async_benchmark.validate'):
                result=analyze(root)
            self.assertEqual(result['groups']['A']['latency_ms'],[100,101,102,103,104])
            self.assertEqual(result['groups']['A']['median_ms'],102)
            self.assertEqual(result['comparisons']['C_vs_A']['median_percent_change'],100)
