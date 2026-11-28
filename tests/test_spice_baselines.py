"""CPU-only correctness gates for the SPICE-style baselines (synthetic data only)."""
import unittest

import numpy as np
import torch

from baselines.spice.predictors import (AnchorRepeat, LayerPrior, Transition, adaptive_depth,
                                        anchor_repeat_batch_scores, check_routing,
                                        occurrence_scores, oracle_scores, previous_pass_scores)
from baselines.spice.simulate import LayerAheadScheduler, simulate, token_groups
from residency.cache import ExpertCache
from residency.execution import execute_routed
from residency.oracle import ranked_scores


def random_routing(n, seed=0, experts=128):
    rng = np.random.default_rng(seed)
    return np.asarray([[[rng.choice(experts, 8, replace=False) for _ in range(48)]
                        for _ in range(3)] for _ in range(n)], np.uint8)


def chained_routing(n, seed=0, permutation_seed=0):
    """Layer l+1 experts are a fixed permutation of layer l's: perfectly predictable."""
    permutation = np.random.default_rng(permutation_seed).permutation(128)
    rng = np.random.default_rng(seed)
    routing = np.empty((n, 3, 48, 8), np.uint8)
    routing[:, :, 0] = [[rng.choice(128, 8, replace=False) for _ in range(3)] for _ in range(n)]
    for layer in range(1, 48):
        routing[:, :, layer] = permutation[routing[:, :, layer - 1]]
    return routing


class PredictorTests(unittest.TestCase):
    def test_routing_validation(self):
        good = random_routing(1)
        check_routing(good)
        bad = good.copy(); bad[0, 0, 0, 1] = bad[0, 0, 0, 0]
        with self.assertRaisesRegex(ValueError, 'Duplicate'): check_routing(bad)
        with self.assertRaisesRegex(ValueError, 'shape'): check_routing(good[:, :2])
        with self.assertRaisesRegex(ValueError, 'integer'): check_routing(good.astype(np.float32))

    def test_occurrence_scores_count_positions(self):
        routing = np.broadcast_to(np.arange(8, dtype=np.uint8), (1, 3, 48, 8)).copy()
        routing[0, 2, :, 7] = 9
        counts = occurrence_scores(routing)
        self.assertEqual(counts[0, 0, 0], 3)
        self.assertEqual(counts[0, 0, 7], 2)
        self.assertEqual(counts[0, 0, 9], 1)
        self.assertEqual(counts.sum(), 48 * 24)

    def test_prior_and_tie_break_bounds(self):
        prior = LayerPrior().fit(random_routing(20))
        np.testing.assert_allclose(prior.distribution.sum(axis=1), 1)
        tie = prior.tie_break()
        self.assertTrue((tie >= 0).all() and (tie < 0.5).all())
        self.assertEqual(prior.pass_scores(4).shape, (4, 48, 128))

    def test_previous_pass_is_causal_and_falls_back(self):
        routing = random_routing(3)
        prior = LayerPrior().fit(random_routing(10, seed=1))
        scores = previous_pass_scores(routing, np.array([-1, 0, 1]), prior)
        np.testing.assert_allclose(scores[0], prior.tie_break())
        expected = occurrence_scores(routing[:1])[0] + prior.tie_break()
        np.testing.assert_allclose(scores[1], expected, rtol=1e-6)
        top = np.argsort(-scores[1], axis=1, kind='stable')[:, :8]
        self.assertTrue((occurrence_scores(routing[:1])[0][np.arange(48)[:, None], top] > 0).all())
        with self.assertRaisesRegex(ValueError, 'earlier'):
            previous_pass_scores(routing, np.array([-1, 2, 1]), prior)

    def test_oracle_matches_live_oracle(self):
        routing = random_routing(2, seed=3)
        scores = oracle_scores(routing)
        np.testing.assert_array_equal(scores[1], ranked_scores(routing[1].transpose(1, 0, 2)))

    def test_transition_recovers_deterministic_chain(self):
        train, test = chained_routing(200, seed=4), chained_routing(5, seed=5)
        prior = LayerPrior().fit(train)
        transition = Transition(prior, l_max=3, alpha=0.01).fit(train)
        presence = transition.presence(10, test[0, :, 10])
        self.assertEqual(presence.shape, (3, 3, 128))
        np.testing.assert_allclose(presence.sum(axis=-1), 8, atol=0.05)
        scores, confidence = transition.predict(10, test[0, :, 10])
        self.assertEqual(scores.shape, (3, 128))
        for h in range(3):
            truth = set(test[0, :, 10 + h + 1].ravel().tolist())
            top = set(np.argsort(-scores[h], kind='stable')[:len(truth)].tolist())
            self.assertEqual(top, truth)
        self.assertTrue((confidence > 0.95).all())

    def test_transition_batch_matches_single_prediction(self):
        train, test = random_routing(30, seed=6), random_routing(4, seed=7)
        prior = LayerPrior().fit(train)
        transition = Transition(prior, l_max=2).fit(train)
        batch = transition.batch_scores(test, horizon=2)
        scores, _ = transition.predict(20, test[3, :, 20])
        np.testing.assert_allclose(batch[3, 22], scores[1], rtol=1e-5)
        np.testing.assert_allclose(batch[0, :2], prior.distribution[:2], rtol=1e-6)
        with self.assertRaisesRegex(ValueError, 'Horizon'): transition.batch_scores(test, horizon=3)

    def test_transition_depth_truncates_at_last_layer(self):
        train = random_routing(10, seed=8)
        prior = LayerPrior().fit(train)
        scores, confidence = Transition(prior, l_max=6).fit(train).predict(44, train[0, :, 44])
        self.assertEqual(scores.shape, (3, 128))
        self.assertEqual(confidence.shape, (3,))
        with self.assertRaisesRegex(ValueError, 'Anchor'):
            Transition(prior).predict(47, train[0, :, 47])

    def test_anchor_repeat_batch_matches_single_prediction(self):
        routing = random_routing(3, seed=9)
        prior = LayerPrior().fit(random_routing(10, seed=10))
        batch = anchor_repeat_batch_scores(routing, prior, horizon=3)
        scores, confidence = AnchorRepeat(prior, l_max=6).predict(5, routing[2, :, 5])
        np.testing.assert_allclose(batch[2, 8], scores[2], rtol=1e-6)
        self.assertTrue((confidence == 1).all())

    def test_adaptive_depth_follows_spice_rule(self):
        self.assertEqual(adaptive_depth([0.1, 0.9, 0.9], l_min=2, tau=0.7), 3)
        self.assertEqual(adaptive_depth([0.9, 0.5, 0.9], l_min=2, tau=0.7), 2)
        self.assertEqual(adaptive_depth([0.1, 0.1], l_min=1, tau=0.7), 1)
        self.assertEqual(adaptive_depth([0.9] * 6, l_min=2, tau=0.7), 6)
        with self.assertRaises(ValueError): adaptive_depth([0.9], l_min=0, tau=0.7)


class SimulatorTests(unittest.TestCase):
    def test_token_groups_respect_capacity_and_order(self):
        rows = [list(range(8)), list(range(4, 12)), list(range(20, 28))]
        self.assertEqual(token_groups(rows, 8), [list(range(8)), list(range(4, 12)), list(range(20, 28))])
        self.assertEqual(token_groups(rows, 12), [list(range(12)), list(range(20, 28))])
        self.assertEqual(token_groups(rows, 64), [sorted(set(range(12)) | set(range(20, 28)))])

    def _live_counts(self, routing, capacity, pass_scores=None):
        """Drive the live execute_routed path over a CPU store for the same passes."""
        from baselines.spice.simulate import _store
        cache = ExpertCache(_store(capacity))
        scheduler = LayerAheadScheduler(cache, lookahead=4, predicted_per_layer=8)
        scheduler.score_tie_rule = 'expert_id'
        kernel = lambda x, buffers, weights, ids: x
        for row in range(len(routing)):
            scheduler.begin_pass(None if pass_scores is None else pass_scores[row])
            for layer in range(48):
                ids = torch.tensor(routing[row, :, layer].astype(np.int64))
                execute_routed(scheduler, layer, torch.zeros(3, 1), torch.ones(3, 8), ids, kernel)
            scheduler.end_pass()
        return dict(hits=cache.hits, misses=cache.misses,
                    mandatory_loads=scheduler.metrics['mandatory_loads'],
                    speculative_loads=scheduler.metrics['speculative_loads'])

    def test_simulation_matches_live_execution_path(self):
        routing = random_routing(4, seed=11)
        scores = oracle_scores(np.roll(routing, 1, axis=0))  # imperfect guidance
        for capacity in (8, 64):
            for pass_scores in (None, scores):
                live = self._live_counts(routing, capacity, pass_scores)
                result = simulate(routing, [range(4)], capacity=capacity, pass_scores=pass_scores)
                self.assertEqual({k: result[k] for k in live}, live, (capacity, pass_scores is None))

    def test_simulation_accounting_invariants(self):
        routing = random_routing(6, seed=12)
        prior = LayerPrior().fit(random_routing(10, seed=13))
        result = simulate(routing, [range(3), range(3, 6)], capacity=64, pass_scores=prior.pass_scores(6))
        self.assertEqual(result['passes'], 6)
        self.assertEqual(result['segments'], 2)
        self.assertEqual(result['loads'], result['mandatory_loads'] + result['speculative_loads'])
        self.assertLessEqual(result['speculative_used'], result['speculative_loads'])
        self.assertEqual(result['misses'], result['mandatory_loads'])
        self.assertFalse(result['cost_model']['measured'])
        demand = simulate(routing, [range(6)], capacity=6144)
        distinct = sum(len(set(routing[r, :, l].ravel())) for r in range(6) for l in range(48))
        self.assertEqual(demand['misses'] + demand['hits'], distinct)
        self.assertEqual(demand['misses'], len({(l, e) for l in range(48) for e in routing[:, :, l].ravel()}))
        self.assertIn('extrapolated', demand['cost_model']['coefficients'])

    def test_perfect_layer_ahead_beats_demand(self):
        routing = chained_routing(6, seed=14)
        prior = LayerPrior().fit(chained_routing(100, seed=15))
        transition = Transition(prior, l_max=4, alpha=0.01).fit(chained_routing(300, seed=16))
        # K=24 covers a pass's ~23 distinct experts per layer; K=8 cannot.
        demand = simulate(routing, [range(6)], capacity=256)
        spice = simulate(routing, [range(6)], capacity=256, pass_scores=prior.pass_scores(6),
                         layer_ahead=transition, l_min=2, tau=0.7, predicted_per_layer=24)
        self.assertLess(spice['mandatory_loads'], demand['mandatory_loads'] // 4)
        self.assertGreater(spice['prefetch_use_fraction'], 0.85)
        self.assertGreater(spice['mean_confident_depth'], 3)

    def test_layer_updates_are_causal(self):
        from baselines.spice.simulate import _store
        cache = ExpertCache(_store(8))
        scheduler = LayerAheadScheduler(cache)
        scheduler.score_tie_rule = 'expert_id'
        with self.assertRaises(RuntimeError): scheduler.set_layer_predictions(1, np.zeros((1, 128)), 1)
        scheduler.begin_pass(np.zeros((48, 128)))
        row = np.arange(128, dtype=float)[None]
        with self.assertRaisesRegex(RuntimeError, 'after the current'):
            scheduler.set_layer_predictions(0, row, 1)
        scheduler.set_layer_predictions(1, np.vstack([row, row]), keep=1)
        self.assertEqual({e for l, e in scheduler.selected if l == 1}, set(range(120, 128)))
        self.assertFalse({k for k in scheduler.selected if k[0] == 2})
        scheduler.prepare_layer(0)
        with self.assertRaisesRegex(RuntimeError, 'unprepared'):
            scheduler.set_layer_predictions(1, row, 1)
        with self.assertRaisesRegex(ValueError, 'pass-start'):
            simulate(random_routing(1), [range(1)], capacity=8, layer_ahead=object())

    def test_union_update_keeps_earlier_anchor_selections(self):
        from baselines.spice.simulate import _store
        low, high = np.arange(128, dtype=float)[None], -np.arange(128, dtype=float)[None]
        for update, expected in (('replace', set(range(8))), ('union', set(range(8)) | set(range(120, 128)))):
            scheduler = LayerAheadScheduler(ExpertCache(_store(64)))
            scheduler.score_tie_rule, scheduler.update = 'expert_id', update
            scheduler.begin_pass(np.zeros((48, 128)))
            scheduler.set_layer_predictions(2, np.vstack([low, low]), keep=1)   # anchor 1: layer 2 -> 120..127
            scheduler.prepare_layer(0); scheduler.finish_layer(0)
            scheduler.set_layer_predictions(2, high, keep=1)                     # anchor 2: layer 2 -> 0..7
            self.assertEqual({e for l, e in scheduler.selected if l == 2}, expected)
            self.assertFalse({k for k in scheduler.selected if k[0] == 3})      # beyond keep, never selected
            scheduler.abort_pass()

    def test_refuses_scheduler_environment_overrides(self):
        from unittest import mock
        with mock.patch.dict('os.environ', {'VPR_PREFETCH_LOOKAHEAD': '2'}):
            with self.assertRaisesRegex(RuntimeError, 'VPR_PREFETCH_LOOKAHEAD'):
                simulate(random_routing(1), [range(1)], capacity=8)


class EvaluateCliTests(unittest.TestCase):
    def test_json_writer_accepts_numpy_scalars(self):
        import json, tempfile
        from pathlib import Path
        from baselines.spice.evaluate import write_json
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'x.json'
            write_json(path, dict(flag=np.bool_(True), value=np.float64(0.5), count=np.int64(3),
                                  array=np.arange(2)))
            self.assertEqual(json.loads(path.read_text()),
                             dict(flag=True, value=0.5, count=3, array=[0, 1]))

    def _dataset(self):
        rng = np.random.default_rng(20)
        splits = ['train'] * 6 + ['validation'] * 2
        prompt_ids, pass_indices, rows = [], [], []
        for request, split in enumerate(splits):
            for step in range(3):
                prompt_ids.append(f'p{request}'); pass_indices.append(step); rows.append(split)
        n = len(prompt_ids)
        routing = random_routing(n, seed=21)
        data = dict(prompt_ids=np.array(prompt_ids), splits=np.array(rows),
                    pass_indices=np.array(pass_indices), run_ids=np.array(['r'] * n),
                    attempt_ids=np.array(['a'] * n),
                    request_ids=np.array([f'q{p}' for p in prompt_ids]),
                    routing=routing, Y=(occurrence_scores(routing) > 0).astype(np.uint8),
                    X=rng.standard_normal((n, 2, 2048)).astype(np.float16))
        return data

    def _checkpoint(self, path, seed):
        rng = np.random.default_rng(seed)
        np.savez(path, w1=rng.standard_normal((2, 4096)), b1=np.zeros(2), w2=rng.standard_normal((6144, 2)),
                 b2=np.zeros(6144), mean=np.zeros(4096), scale=np.ones(4096), var=np.ones(4096))

    def test_end_to_end_outputs_and_refuses_overwrite(self):
        import json, tempfile
        from pathlib import Path
        from unittest import mock
        from baselines.spice import evaluate
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / 'data.npz'; dataset.write_bytes(b'placeholder')
            self._checkpoint(root / 'ridge.npz', 1); self._checkpoint(root / 'mlp.npz', 2)
            output = root / 'out'
            argv = ['--dataset', str(dataset), '--output', str(output), '--capacities', '8,64',
                    '--workers', '1', '--ridge-checkpoint', str(root / 'ridge.npz'),
                    '--mlp-checkpoint', str(root / 'mlp.npz'), '--limit-requests', '1']
            with mock.patch.object(evaluate, 'load_dataset', return_value=self._dataset()):
                evaluate.main(argv)
                config = json.loads((output / 'config.json').read_text())
                self.assertEqual((config['requests'], config['passes']), (1, 3))
                prediction = json.loads((output / 'prediction.json').read_text())
                oracle = [r for r in prediction if r['predictor'] == 'oracle' and r['layers'] == '0-47'][0]
                self.assertAlmostEqual(oracle['occurrence8'], oracle['oracle_occurrence8'])
                self.assertEqual({r['horizon'] for r in prediction if r['kind'].startswith('layer')},
                                 set(range(1, 7)))
                residency = json.loads((output / 'residency.json').read_text())
                self.assertEqual(len(residency), 2 * len(evaluate.POLICIES))
                for r in residency:
                    self.assertEqual(r['passes'], 3)
                    if r['policy'] == 'demand':
                        self.assertEqual(r['model_ms_vs_demand'], 1.0)
                        self.assertEqual(r['speculative_loads'], 0)
                self.assertTrue((output / 'complete.json').exists())
                with self.assertRaises(SystemExit):
                    evaluate.main(argv)

    def test_sweep_runs_each_layer_ahead_setting(self):
        import json, tempfile
        from pathlib import Path
        from unittest import mock
        from baselines.spice import evaluate
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / 'data.npz'; dataset.write_bytes(b'placeholder')
            output = root / 'out'
            argv = ['--dataset', str(dataset), '--output', str(output), '--capacities', '8',
                    '--workers', '1', '--policies', 'demand,spice_transition', '--tau', '0.3,0.7',
                    '--l-min', '1,2', '--layer-update', 'replace,union', '--limit-requests', '1']
            with mock.patch.object(evaluate, 'load_dataset', return_value=self._dataset()):
                evaluate.main(argv)
            residency = json.loads((output / 'residency.json').read_text())
            swept = [r for r in residency if r['policy'] == 'spice_transition']
            self.assertEqual(len(swept), 8)
            self.assertEqual({(r['tau'], r['l_min'], r['update']) for r in swept},
                             {(t, m, u) for t in (0.3, 0.7) for m in (1, 2) for u in ('replace', 'union')})
            self.assertTrue(all('model_ms_vs_demand' in r for r in swept))


if __name__ == '__main__':
    unittest.main()
