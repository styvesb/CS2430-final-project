import unittest
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch.nn import functional as F

from prediction.alternatives import (RankProbe, ResidualProbe, RouterProbe,
    GroupedProbe, UnionProbe, AttentionProbe, routing_labels, routing_loss)
from prediction.run_alternatives import Meter, PrototypeProbe, experiments, experiment_name
from prediction.load_alternative import DraftPredictor
from prediction.audit_alternatives import paired_bootstrap


class AlternativeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(2430)
        torch.set_num_threads(2)

    def test_paper_counts_and_shapes(self):
        cases = [(RankProbe(), 792576), (ResidualProbe(), 3348480),
                 (RouterProbe(torch.randn(48, 128, 32)), 464896),
                 (GroupedProbe(), 1120256), (UnionProbe(), 2234368)]
        x = torch.randn(2, 2, 2048)
        for model, expected in cases:
            self.assertEqual(sum(p.numel() for p in model.parameters()), expected)
            shape = (2, 48, 128) if isinstance(model, UnionProbe) else (2, 2, 48, 128)
            self.assertEqual(tuple(model(x).shape), shape)

    def test_folding_router_is_equivalent_and_frozen(self):
        model = RouterProbe(torch.randn(48, 128, 32))
        x = torch.randn(3, 2, 2048)
        torch.testing.assert_close(model(x), model.folded()(x), atol=3e-5, rtol=3e-5)
        model(x).sum().backward()
        self.assertIsNone(model.coefficients.grad)
        self.assertIsNotNone(model.decode.grad)

    def test_ranking_matches_all_pairs_for_token_and_union(self):
        for positives in (8, 19, 24):
            scores = torch.randn(3, 128, requires_grad=True)
            labels = torch.zeros_like(scores)
            labels[:, :positives] = 1
            ns = scores.detach().masked_fill(labels.bool(), -torch.inf).topk(16, -1).indices
            ns = scores.gather(-1, ns)
            reference = F.softplus(ns[:, None, :] - scores[:, :, None])
            reference = (reference*labels[:, :, None]).sum()/(labels.sum()*16)
            reference = .7*F.binary_cross_entropy_with_logits(scores, labels)+.3*reference
            actual = routing_loss(scores, labels)
            torch.testing.assert_close(actual, reference)
            expected_grad, = torch.autograd.grad(reference, scores, retain_graph=True)
            actual_grad, = torch.autograd.grad(actual, scores)
            torch.testing.assert_close(expected_grad, actual_grad)

    def test_token_and_union_metrics_have_distinct_denominators(self):
        # Three disjoint expert sets: a token-perfect predictor covers only 1/3
        # of the full 24-expert union under an eight-slot pass budget.
        routes = torch.arange(24).reshape(1, 3, 1, 8).expand(2, 3, 48, 8)
        y = routing_labels(routes)
        scores = y[:, 1:]*20-10
        meter = Meter('cpu')
        meter.add(scores, routes, y.amax(1), 'token')
        result = meter.result('token')
        self.assertEqual(result['token_recall8'], 1.)
        self.assertAlmostEqual(result['union_recall8'], 1/3)
        self.assertAlmostEqual(result['candidate_union_recall8'], .5)
        self.assertAlmostEqual(result['occurrence8'], 1/3)

    def test_layer_position_attention_early_and_late(self):
        model = AttentionProbe().eval()
        x = torch.randn(2, 2, 2048)
        self.assertEqual(model(x).shape, (2, 2, 48, 128))
        self.assertEqual(model(x[:, :1]).shape, (2, 1, 48, 128))
        self.assertTrue(torch.isfinite(model(x)).all())

    def test_prototypes_blend_valid_marginals(self):
        model = PrototypeProbe(torch.zeros(2048), torch.randn(2048, 64),
            F.normalize(torch.randn(64, 64), dim=-1), torch.full((64, 6144), .0625))
        out = model(torch.randn(2, 2, 2048))
        torch.testing.assert_close(out.sigmoid(), torch.full_like(out, .0625))

    def test_unique_experiment_names(self):
        names = [experiment_name(c) for c in experiments()]
        self.assertEqual(len(names), len(set(names)))

    def test_checkpoint_loader_normalizes_raw_rows_and_folds(self):
        model = RouterProbe(torch.randn(48, 128, 32)).eval()
        raw = torch.randn(3, 2, 2048)
        mean, scale = torch.randn(2048), torch.rand(2048)+.5
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            checkpoint = directory/'best.pt'
            config = dict(kind='p3', task='token')
            torch.save(dict(config=config, state=model.state_dict(), mean=mean, scale=scale), checkpoint)
            result = directory/'result.json'
            result.write_text(json.dumps(dict(config=config, checkpoint=str(checkpoint))))
            loaded = DraftPredictor(result)
            torch.testing.assert_close(loaded(raw), model((raw-mean)/scale), atol=3e-5, rtol=3e-5)
            with self.assertRaises(ValueError):
                loaded(raw[:, :, :5])
            loaded.bfloat16()
            self.assertEqual(loaded.mean.dtype, torch.float32)
            torch.testing.assert_close(loaded.mean, mean)
            torch.testing.assert_close(loaded.scale, scale)
            self.assertEqual(loaded(raw).dtype, torch.bfloat16)

    def test_paired_bootstrap_preserves_request_pairs(self):
        needed = np.array([10, 20, 30])
        a, b = np.array([5, 10, 15]), np.array([4, 8, 12])
        result = paired_bootstrap(a, b, needed, repeats=100)
        self.assertAlmostEqual(result['difference'], .1)
        np.testing.assert_allclose(result['ci95'], [.1, .1])
        same = paired_bootstrap(a, a, needed, repeats=100)
        self.assertEqual(same['ci95'], [0., 0.])


if __name__ == '__main__':
    unittest.main()
