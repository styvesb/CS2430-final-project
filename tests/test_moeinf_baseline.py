"""CPU-only correctness gates for the MoE-Infinity-style baseline (synthetic data).

`reference_find_most_similar` / `reference_predict` are line-by-line ports of the released
MoE-Infinity functions (torch, CPU instead of cuda:0) and are the ground truth here.
"""
import unittest

import numpy as np
import torch
from torch import nn

from baselines.moeinf.predictor import (EAMC, EXPERTS, LAYERS, MoEInfinity, decay,
                                        history_before_pass, request_matrices)


def reference_find_most_similar(collection, matrix, layer_idx):
    cos = nn.CosineSimilarity(dim=2, eps=1e-6)
    collection = torch.as_tensor(collection).clone()
    capacity = len(collection)
    copy = collection.clone()
    copy[:, : (layer_idx + 1), :] = 1e-9
    copy /= torch.sum(copy, dim=2, keepdims=True)
    m = torch.from_numpy(np.array(matrix, np.float32))
    m /= torch.sum(m, dim=1, keepdims=True)
    rep = torch.concat([m[None, ...]] * capacity, dim=0)
    rep = torch.nan_to_num(rep)
    sim = cos(rep, copy)
    return int(torch.argmin(1 - torch.mean(sim, dim=1)).item())


def reference_predict(collection, matrix, layer_idx):
    idx = reference_find_most_similar(collection, matrix, layer_idx)
    expert_matrix = np.array(collection[idx], np.float64)
    expert_matrix[:layer_idx, :] = 0
    f = lambda x, l, L: -1 / (L + 1) * (x - l) + 1
    for l in range(layer_idx, LAYERS):
        expert_matrix[l] = (expert_matrix[l] + 1e-8) * f(l, layer_idx, LAYERS)
    return idx, expert_matrix


def random_eams(count, seed):
    rng = np.random.default_rng(seed)
    base = rng.dirichlet(np.ones(EXPERTS) * .2, size=(count, LAYERS))
    return np.stack([rng.multinomial(300, row) for row in base.reshape(-1, EXPERTS)]).reshape(
        count, LAYERS, EXPERTS).astype(np.float32)


class MatchTests(unittest.TestCase):
    def setUp(self):
        self.collection = random_eams(40, 0)
        self.prior = np.full((LAYERS, EXPERTS), 1 / EXPERTS, np.float32)
        self.eamc = EAMC(self.collection, self.prior)

    def test_matches_released_code_for_every_anchor(self):
        # queries are noisy partial copies of stored EAMs, so matches are non-trivial
        rng = np.random.default_rng(1)
        queries = np.stack([rng.binomial(self.collection[i % 40].astype(int), .3)
                            for i in range(12)]).astype(np.float32)
        matches = self.eamc.match(queries)
        for q in range(len(queries)):
            for anchor in (-1, 0, 5, 23, 46):
                idx, _ = reference_predict(self.collection, queries[q], anchor)
                self.assertEqual(matches[q, anchor + 1], idx, (q, anchor))

    def test_scores_match_released_predict(self):
        rng = np.random.default_rng(2)
        query = rng.binomial(self.collection[3].astype(int), .4).astype(np.float32)
        for anchor in (0, 10, 46):
            idx, expected = reference_predict(self.collection, query, anchor)
            got = self.eamc.scores(np.array([idx]), anchor)[0]
            np.testing.assert_allclose(got, expected[anchor + 1:], rtol=1e-6)

    def test_self_match_and_decay(self):
        matches = self.eamc.match(self.collection[:5])
        self.assertTrue((matches[:, 0] == np.arange(5)).all())
        self.assertAlmostEqual(float(decay(5, 5)), 1.0)
        self.assertAlmostEqual(float(decay(47, 5)), 1 - 42 / 49)

    def test_in_pass_routing_cannot_change_the_match(self):
        # Query layers <= anchor are compared against a uniform vector for every candidate.
        rng = np.random.default_rng(3)
        history = rng.binomial(self.collection[7].astype(int), .3).astype(np.float32)
        changed = history.copy(); changed[:10] += rng.integers(0, 9, (10, EXPERTS))
        self.assertEqual(self.eamc.match(history[None])[0, 10], self.eamc.match(changed[None])[0, 10])


class HistoryTests(unittest.TestCase):
    def test_history_is_causal_and_per_request(self):
        occ = np.random.default_rng(0).integers(0, 3, (6, LAYERS, EXPERTS)).astype(np.float32)
        segments = [[0, 1, 2], [3, 4, 5]]
        h = history_before_pass(occ, segments)
        self.assertEqual(h[0].sum(), 0); self.assertEqual(h[3].sum(), 0)
        np.testing.assert_array_equal(h[2], occ[0] + occ[1])
        np.testing.assert_array_equal(h[5], occ[3] + occ[4])
        np.testing.assert_array_equal(request_matrices(occ, segments)[1], occ[3:].sum(0))

    def test_first_pass_uses_prior_and_interfaces(self):
        eams = random_eams(10, 4)
        prior = np.random.default_rng(5).dirichlet(np.ones(EXPERTS), LAYERS).astype(np.float32)
        history = np.zeros((2, LAYERS, EXPERTS), np.float32); history[1] = eams[2] * .2
        model = MoEInfinity(EAMC(eams, prior), history)
        scores = model.pass_scores()
        np.testing.assert_allclose(scores[0], prior)
        self.assertFalse(np.allclose(scores[1], prior))
        s, c = model.predict(10, None, row=1)
        self.assertEqual((s.shape, c.shape), ((6, EXPERTS), (6,)))
        s0, _ = model.predict(10, None, row=0)
        np.testing.assert_allclose(s0, prior[11:17])
        s, _ = model.predict(45, None, row=1)
        self.assertEqual(len(s), 2)
        self.assertEqual(model.batch_scores(1).shape, (2, LAYERS, EXPERTS))
        with self.assertRaises(ValueError): model.predict(47, None, row=1)


if __name__ == '__main__':
    unittest.main()
