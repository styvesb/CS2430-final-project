import unittest
import numpy as np
import torch
from baselines.policy import residual_head


@unittest.skipUnless(residual_head.CHECKPOINT.exists(), 'residual checkpoint not on this machine')
class ResidualHeadTests(unittest.TestCase):
    def test_scores_match_direct_forward_and_batching(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(5, 2, 2048)).astype(np.float32)
        scores = residual_head.residual_scores(x)
        self.assertEqual(scores.shape, (5, 48, 128))
        self.assertTrue(np.isfinite(scores).all())
        model, mean, scale = residual_head.load()
        with torch.inference_mode():
            direct = model(((torch.from_numpy(x) - mean) / scale).flatten(1)).numpy()
        np.testing.assert_allclose(scores, direct, rtol=0, atol=0)
        np.testing.assert_allclose(residual_head.residual_scores(x, batch=2), scores, rtol=0, atol=1e-5)

    def test_rejects_nonfinite_scores(self):
        x = np.full((1, 2, 2048), np.nan, np.float32)
        with self.assertRaises(ValueError):
            residual_head.residual_scores(x)


if __name__ == '__main__':
    unittest.main()
