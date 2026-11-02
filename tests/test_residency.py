"""CPU-only correctness tests; no vLLM import, model load, or training."""
import unittest
from unittest.mock import Mock
import numpy as np
import torch

from residency import (ExpertCache, TorchExpertStore, ResidencyScheduler,
                       DraftRidgePredictor, PredictionMailbox, execute_routed)
from residency.smoke import run, reference_kernel


def fixture(capacity=2, layers=3, experts=4, predicted=1):
    weights = {(l, e): (torch.tensor([float(l * 10 + e)]),)
               for l in range(layers) for e in range(experts)}
    store = TorchExpertStore(weights, capacity * 4 + 3, device='cpu')
    cache = ExpertCache(store)
    scheduler = ResidencyScheduler(cache, layers=layers, experts=experts,
                                   predicted_per_layer=predicted, lookahead=2)
    return store, cache, scheduler


class ResidencyTests(unittest.TestCase):
    def test_load_evict_mapping_and_capacity(self):
        store, cache, _ = fixture()
        pointers = [t.data_ptr() for t in store.buffers]
        cache.admit((0, 0))
        cache.admit((1, 1))
        slot = cache.admit((2, 2), victim=(0, 0))
        self.assertEqual(store.buffers[0][slot].item(), 22)
        self.assertNotIn((0, 0), cache.resident)
        self.assertEqual(len(set(cache.resident.values())), 2)
        self.assertEqual(pointers, [t.data_ptr() for t in store.buffers])
        self.assertLessEqual(store.allocated_bytes, 11)

    def test_protection_expiration_deadlines_and_demand_override(self):
        _, cache, scheduler = fixture()
        scores = np.zeros((3, 4))
        scores[:, 1] = [1, 100, 10000]  # cross-layer score scales irrelevant
        scheduler.begin_pass(scores)
        self.assertEqual(set(cache.resident), {(0, 1), (1, 1)})
        self.assertEqual(scheduler.protected, {(0, 1), (1, 1)})
        scheduler.prepare_layer(0)
        mapping = scheduler.ensure_experts(0, [2, 3])
        self.assertEqual(set(mapping), {2, 3})
        self.assertEqual(set(cache.resident), {(0, 2), (0, 3)})
        scheduler.finish_layer(0)
        self.assertNotIn((0, 1), scheduler.protected)
        self.assertEqual(set(cache.resident), {(1, 1), (2, 1)})

    def test_skip_speculation_and_resident_score_tie(self):
        _, cache, scheduler = fixture(capacity=1)
        cache.admit((0, 3))
        scheduler.begin_pass(np.zeros((3, 4)))
        self.assertEqual(set(cache.resident), {(0, 3)})
        self.assertEqual(cache.loads, 1)
        scheduler.prepare_layer(0)
        scheduler.ensure_experts(0, [3])
        scheduler.finish_layer(0)
        self.assertEqual(set(cache.resident), {(1, 0)})

    def test_lower_value_victim_then_lru(self):
        _, cache, scheduler = fixture(capacity=3)
        for key in [(2, 3), (2, 2), (1, 1)]:
            cache.admit(key)
        scheduler.begin_pass(None)
        scheduler.prepare_layer(0)
        scheduler.ensure_experts(0, [0])
        self.assertNotIn((2, 3), cache.resident)
        self.assertIn((2, 2), cache.resident)

    def test_failed_transfer_never_publishes_corrupt_mapping(self):
        store, cache, _ = fixture(capacity=1)
        cache.admit((0, 0))
        store.load = Mock(side_effect=RuntimeError('copy failed'))
        with self.assertRaisesRegex(RuntimeError, 'copy failed'):
            cache.admit((0, 1), (0, 0))
        self.assertEqual(cache.resident, {})

    def test_demand_lock_and_oversized_request_fail_before_mutation(self):
        _, cache, scheduler = fixture()
        scheduler.begin_pass(None)
        scheduler.prepare_layer(0)
        scheduler.ensure_experts(0, [0, 1])
        before = dict(cache.resident)
        with self.assertRaisesRegex(ValueError, 'Demand exceeds'):
            scheduler.ensure_experts(0, [2])
        self.assertEqual(before, cache.resident)
        scheduler.release_experts()
        scheduler.ensure_experts(0, [2])
        self.assertIn((0, 2), cache.resident)

    def test_consecutive_passes_and_invalid_lifecycle(self):
        _, cache, scheduler = fixture(layers=1)
        with self.assertRaises(RuntimeError):
            scheduler.prepare_layer(0)
        for _ in range(2):
            scheduler.begin_pass(None)
            with self.assertRaises(RuntimeError):
                scheduler.begin_pass(None)
            with self.assertRaises(RuntimeError):
                scheduler.end_pass()
            scheduler.prepare_layer(0)
            scheduler.ensure_experts(0, [0])
            scheduler.finish_layer(0)
            scheduler.end_pass()
        self.assertEqual(cache.loads, 1)
        self.assertEqual(cache.hits, 1)
        self.assertFalse(scheduler.protected)

    def test_invalid_prediction_and_ids(self):
        _, _, scheduler = fixture()
        for scores in [np.zeros((2, 4)), np.full((3, 4), np.nan)]:
            with self.assertRaises(ValueError):
                scheduler.begin_pass(scores)
            self.assertFalse(scheduler.active)
        scheduler.begin_pass(None)
        scheduler.prepare_layer(0)
        for ids in [[-1], [4], [0.5]]:
            with self.assertRaises(ValueError):
                scheduler.ensure_experts(0, ids)

    def test_real_tensor_execution_matches_full_residency(self):
        run()

    def test_kernel_failure_aborts_and_releases_demand(self):
        _, _, scheduler = fixture(layers=1)
        scheduler.begin_pass(None)
        with self.assertRaisesRegex(RuntimeError, 'kernel failed'):
            execute_routed(scheduler, 0, torch.zeros(1, 1), torch.ones(1, 1),
                           torch.tensor([[0]]), Mock(side_effect=RuntimeError('kernel failed')))
        self.assertFalse(scheduler.active)
        self.assertFalse(scheduler.locked)
        scheduler.begin_pass(None)
        scheduler.abort_pass()

    def test_oversized_token_rejected_before_loading(self):
        _, cache, scheduler = fixture(capacity=1, layers=1)
        scheduler.begin_pass(None)
        with self.assertRaisesRegex(ValueError, 'complete token'):
            execute_routed(scheduler, 0, torch.zeros(1, 1), torch.ones(1, 2),
                           torch.tensor([[0, 1]]), Mock())
        self.assertEqual(cache.loads, 0)
        scheduler.abort_pass()

    def test_invalid_store_configuration(self):
        with self.assertRaises(ValueError):
            TorchExpertStore({(0, 0): (torch.zeros(4),)}, 15, device='cpu')
        with self.assertRaises(ValueError):
            TorchExpertStore({(0, 0): (torch.zeros(4),),
                             (0, 1): (torch.zeros(5),)}, 100, device='cpu')

    def test_mailbox_never_uses_mismatched_or_repeated_proposal(self):
        predictor = Mock()
        predictor.predict.return_value = np.zeros((48, 128))
        mailbox = PredictionMailbox(predictor)
        mailbox.publish(('request-a', 1), 'features')
        with self.assertRaises(RuntimeError):
            mailbox.publish(('request-a', 2), 'features')
        self.assertIsNone(mailbox.take(('request-b', 1)))
        mailbox.publish(('request-a', 2), 'features')
        self.assertEqual(mailbox.take(('request-a', 2)).shape, (48, 128))
        self.assertIsNone(mailbox.take(('request-a', 2)))

    def test_predictor_preserves_rounding_order_and_expert_index(self):
        scaler, ridge = Mock(), Mock()
        scaler.n_features_in_ = 4096
        # Shape-only coefficient view avoids allocating/training a model.
        ridge.coef_ = np.broadcast_to(np.float32(0), (6144, 4096))
        ridge.intercept_ = np.zeros(6144)
        scaler.transform.side_effect = lambda x: x
        ridge.predict.return_value = np.arange(6144).reshape(1, 6144)
        predictor = DraftRidgePredictor(scaler, ridge)
        features = np.linspace(-1, 1, 4096).reshape(2, 2048)
        scores = predictor.predict(features)
        actual = scaler.transform.call_args.args[0]
        np.testing.assert_array_equal(actual, features.astype(np.float16).astype(np.float32).reshape(1, 4096))
        self.assertEqual(scores[47, 127], 6143)
        self.assertEqual(actual.dtype, np.float32)


if __name__ == '__main__':
    unittest.main()
