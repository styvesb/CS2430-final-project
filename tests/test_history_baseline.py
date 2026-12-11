import unittest

import numpy as np

from baselines.history.predictors import blend, ema_union


class HistoryTests(unittest.TestCase):
    def test_previous_pass_and_causality(self):
        y = np.random.default_rng(0).integers(0, 2, (6, 2, 3)).astype(np.uint8)
        segments = [[0, 1, 2], [3, 4, 5]]
        h = ema_union(y, segments, 0.0)
        self.assertEqual(h[0].sum(), 0); self.assertEqual(h[3].sum(), 0)
        np.testing.assert_array_equal(h[2], y[1]); np.testing.assert_array_equal(h[4], y[3])
        changed = y.copy(); changed[2] = 1 - changed[2]          # a later pass never affects an earlier row
        np.testing.assert_array_equal(ema_union(changed, segments, .5)[:3][:2], ema_union(y, segments, .5)[:3][:2])

    def test_weights_and_limit(self):
        y = np.zeros((4, 1, 1), np.uint8); y[0] = 1
        h = ema_union(y, [[0, 1, 2, 3]], 0.5)[:, 0, 0]
        self.assertAlmostEqual(float(h[1]), 1.0)                  # only pass 0 seen
        self.assertAlmostEqual(float(h[2]), 0.5 / 1.5)            # weights 1 (pass 1), .5 (pass 0)
        self.assertAlmostEqual(float(h[3]), .25 / 1.75)
        freq = ema_union(np.ones((3, 1, 1), np.uint8), [[0, 1, 2]], 0.9)
        self.assertAlmostEqual(float(freq[2, 0, 0]), 1.0)
        with self.assertRaises(ValueError): ema_union(y, [[0]], 1.0)

    def test_blend(self):
        np.testing.assert_allclose(blend(np.ones((1, 1, 2)), np.array([[[0., 1.]]]), 2.0), [[[1., 3.]]])
        with self.assertRaises(ValueError): blend(np.ones(1), np.ones(1), -1)


if __name__ == '__main__':
    unittest.main()
