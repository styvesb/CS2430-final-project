"""Correctness checks for the CPU projection benchmark; no timing assertions."""

from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from benchmark_ridge_inference import (GROUPS, build_features, distribution,
                                       project, projection_plan, timed_sequence)


class RidgeInferenceTests(unittest.TestCase):
    def test_grouped_outputs_match_full_head_and_share_parameters(self):
        rng = np.random.default_rng(2430)
        weights = rng.standard_normal((6144, 17), dtype=np.float32)
        bias = rng.standard_normal(6144, dtype=np.float32)
        x = rng.standard_normal((1, 17), dtype=np.float32)
        reference = project(x, weights, bias)
        for group in GROUPS:
            plan = projection_plan(weights, bias, group)
            total, first, outputs = timed_sequence(x, plan)
            self.assertEqual(len(plan), 48 // group)
            self.assertLessEqual(first, total)
            self.assertEqual(outputs[0].shape, (1, group * 128))
            np.testing.assert_allclose(np.concatenate(outputs, axis=1), reference,
                                       rtol=1e-5, atol=1e-5)
            for w, b in plan:
                self.assertTrue(np.shares_memory(w, weights))
                self.assertTrue(np.shares_memory(b, bias))

    def test_single_pass_features_preserve_existing_order_and_dtype(self):
        draft = np.arange(4096, dtype=np.float16).reshape(2, 2048)
        history = (np.arange(6144) % 2).astype(np.uint8).reshape(48, 128)
        for predictor, width in [('draft', 4096), ('combined', 10240)]:
            features = build_features(draft, history, predictor)
            self.assertEqual(features.shape, (1, width))
            self.assertEqual(features.dtype, np.float32)
            np.testing.assert_array_equal(features[0, :4096], draft.reshape(-1))
            if predictor == 'combined':
                np.testing.assert_array_equal(features[0, 4096:], history.reshape(-1))

    def test_timing_distribution_units(self):
        result = distribution([1000, 2000, 3000])
        self.assertEqual(result['median_us'], 2.)
        self.assertEqual(result['std_us'], 1.)
        self.assertEqual(result['n'], 3)

    def test_tiny_cli_exports_batch_one_timings(self):
        from build_history import add_history
        from dataset_utils import save_npz
        from test_dataset_pipeline import fixture
        root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / 'fixture.npz', Path(tmp) / 'benchmark'
            save_npz(source, **add_history(fixture()))
            environment = {**os.environ, 'VECLIB_MAXIMUM_THREADS': '4',
                           'OPENBLAS_NUM_THREADS': '4', 'OMP_NUM_THREADS': '4'}
            result = subprocess.run([sys.executable, '-B', str(root / 'benchmark_ridge_inference.py'),
                                     '--dataset', str(source), '--predictor', 'draft',
                                     '--output-dir', str(output), '--warmups', '1',
                                     '--repeats', '3', '--call-repeats', '2'],
                                    env=environment, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads((output / 'results.json').read_text())
            self.assertEqual(data['batch_size'], 1)
            self.assertEqual(data['alpha'], 10000.)
            self.assertFalse(data['test_evaluated'])
            self.assertEqual(data['train_passes'], 2)
            self.assertEqual(data['validation_passes'], 2)
            for group, values in data['strategies'].items():
                self.assertEqual(values['total']['n'], 3)
                self.assertEqual(values['per_call']['n'], 2 * 48 // int(group))
                self.assertTrue(data['equivalence'][group]['passed'])


if __name__ == '__main__':
    unittest.main()
