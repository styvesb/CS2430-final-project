"""Bounded CPU-only diagnostic logging checks."""
import importlib.util
from pathlib import Path
import tempfile
import unittest


class TransferDebugTests(unittest.TestCase):
    def test_trace_bounds_and_monotonic_intervals(self):
        spec=importlib.util.spec_from_file_location('transfer_debug_script',
            Path(__file__).resolve().parents[1]/'scripts/cuda_transfer_debug.py')
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as folder:
            trace=module.Trace(Path(folder)/'trace.jsonl',limit=4)
            self.assertEqual(trace.call('value',lambda:7),7)
            self.assertEqual(trace.events[1]['phase'],'end')
            self.assertGreaterEqual(trace.events[1]['duration_ns'],0)
            self.assertGreaterEqual(trace.events[1]['timestamp_ns'],trace.events[0]['timestamp_ns'])
            def fail():raise ValueError('expected')
            with self.assertRaises(ValueError):trace.call('error',fail)
            trace.call('dropped',lambda:None)
            self.assertEqual(len(trace.events),4)
            self.assertEqual(trace.dropped,2)
            self.assertEqual(len((Path(folder)/'trace.jsonl').read_text().splitlines()),4)
