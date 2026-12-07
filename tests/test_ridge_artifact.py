"""Small deterministic artifact fixtures, no model training or GPU use."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from prediction.export_draft_ridge import selected_rows
from residency import RidgeArtifact, DraftResidencyController
from test_residency import fixture


class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name) / 'fixture.npz'
        coef = np.zeros((6144, 4096), dtype=np.float32)
        coef[:, 0] = np.linspace(-1, 1, 6144)
        coef[:, -1] = np.linspace(1, -1, 6144)
        cls.ridge = Ridge()
        cls.ridge.coef_ = coef
        cls.ridge.intercept_ = np.linspace(-.5, .5, 6144, dtype=np.float32)
        cls.ridge.n_features_in_ = 4096
        cls.scaler = StandardScaler()
        cls.scaler.mean_ = np.linspace(-1, 1, 4096)
        cls.scaler.scale_ = np.linspace(1, 2, 4096)
        cls.scaler.var_ = cls.scaler.scale_ ** 2
        cls.scaler.n_features_in_ = 4096
        metadata = {'schema_version': 1, 'feature_order': 'draft_step,hidden_dimension',
                    'output_order': 'layer,expert',
                    'preprocessing': 'float16,float32,standard_scaler'}
        np.savez_compressed(cls.path, coef=coef, intercept=cls.ridge.intercept_,
                            mean=cls.scaler.mean_, scale=cls.scaler.scale_,
                            var=cls.scaler.var_, metadata_json=json.dumps(metadata))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_exported_scores_match_sklearn_and_reject_bad_features(self):
        predictor = RidgeArtifact(self.path)
        features = np.random.default_rng(2430).normal(size=(2, 2048))
        expected = self.ridge.predict(self.scaler.transform(
            features.astype(np.float16).astype(np.float32).reshape(1, 4096)))
        np.testing.assert_allclose(predictor.predict(features).reshape(1, 6144), expected,
                                   rtol=1e-6, atol=1e-6)
        for invalid in [np.zeros(4096), np.full((2, 2048), np.inf), np.full((2, 2048), 1e10)]:
            with self.assertRaises(ValueError):
                predictor.predict(invalid)

    def test_load_once_and_scheduler_handoff(self):
        _, _, scheduler = fixture(capacity=2, layers=48, experts=128)
        controller = DraftResidencyController.from_artifact(scheduler, self.path)
        predictor = controller.mailbox.predictor
        for proposal in range(2):
            controller.proposal_complete(('request', proposal), np.zeros((2, 2048)))
            controller.begin_verification(('request', proposal))
            self.assertEqual(scheduler.scores.shape, (48, 128))
            for layer in range(48):
                scheduler.prepare_layer(layer)
                scheduler.ensure_experts(layer, [0, 127])
                scheduler.finish_layer(layer)
            controller.end_verification()
            self.assertIs(predictor, controller.mailbox.predictor)

    def test_selected_rows_skip_excluded_values(self):
        path = Path(self.tmp.name) / 'rows.npz'
        x = np.array([[1, 2], [np.nan, np.nan], [3, 4]], dtype=np.float16)
        np.savez_compressed(path, X=x)
        np.testing.assert_array_equal(selected_rows(path, 'X', np.array([0, 2])), [[1, 2], [3, 4]])

    def test_inference_import_does_not_load_training_or_torch(self):
        result = subprocess.run([sys.executable, '-c',
            "import sys; from residency import RidgeArtifact; "
            "assert 'torch' not in sys.modules; assert 'sklearn' not in sys.modules; "
            "assert 'prediction.export_draft_ridge' not in sys.modules"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
