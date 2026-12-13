import unittest

import numpy as np

from baselines.policy.learned_evict import CAP, EXPERTS, KEYS, LAYERS, HistoryState, next_use_labels


class LearnedEvictTests(unittest.TestCase):
    def test_online_per_layer_updates_match_whole_pass_updates(self):
        rng = np.random.default_rng(3)
        occ = rng.random((9, KEYS)) < 0.15
        prior = rng.random(KEYS).astype(np.float32); sc = rng.standard_normal((9, KEYS)).astype(np.float32); sn = rng.standard_normal((9, KEYS)).astype(np.float32)
        a, b = HistoryState(prior), HistoryState(prior)
        idx_all = np.arange(KEYS)
        for t in range(9):
            fa_a = a.ahead(idx_all, sc[t], sn[t]); fa_b = b.ahead(idx_all, sc[t], sn[t])
            np.testing.assert_allclose(fa_a, fa_b)
            a.update(idx_all, occ[t].astype(float)); fr_a = a.ran(idx_all, occ[t].astype(np.float32), sn[t])
            fr_b = np.zeros_like(fr_a)
            for layer in range(LAYERS):
                block = np.arange(layer * EXPERTS, (layer + 1) * EXPERTS)
                b.update(block, occ[t, block].astype(float)); fr_b[block] = b.ran(block, occ[t, block].astype(np.float32), sn[t])
            np.testing.assert_allclose(fr_a, fr_b)
            a.end_pass(); b.end_pass()

    def test_labels_count_idle_passes_and_censor(self):
        T = CAP + 6
        occ = np.zeros((T, KEYS), bool)
        occ[0, 0] = True; occ[2, 0] = True              # key 0 used in passes 0 and 2
        occ[1, 1] = True                               # key 1 used in pass 1 only
        ahead, ran = next_use_labels(occ)
        self.assertEqual(ahead[0, 0], 0); self.assertEqual(ahead[1, 0], 1)          # idle passes before next use
        self.assertEqual(ran[0, 0], 1)                  # next pass 1 does not use it, pass 2 does: one idle pass
        self.assertEqual(ahead[0, 1], 1); self.assertEqual(ran[0, 1], 0)
        self.assertEqual(ahead[10, 0], -1)              # never used again and fewer than CAP passes left: censored
        self.assertEqual(ahead[0, 5], CAP)              # never used, enough passes left: capped

    def test_age_and_history_bits(self):
        h = HistoryState(np.zeros(KEYS)); idx = np.arange(KEYS)
        used = np.zeros(KEYS); used[7] = 1
        h.update(idx, used); h.end_pass()
        h.update(idx, np.zeros(KEYS)); h.end_pass()
        f = h.ahead(idx, np.zeros(KEYS), np.zeros(KEYS))
        self.assertEqual(f[7, 4], 2)                    # age: last used two passes ago
        self.assertEqual(f[7, 5], 1); self.assertEqual(f[7, 6], 0)    # one use in the last four, not used last pass


if __name__ == '__main__':
    unittest.main()
