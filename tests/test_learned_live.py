import unittest

import numpy as np

from baselines.policy import learned_live
from baselines.policy.learned_evict import KEYS, LearnedEvictMixin, LearnedEvictScheduler, HistoryState
from baselines.spice.simulate import simulate
from residency.scheduler import ResidencyScheduler


class Toy:
    """Deterministic stand-in scorer: expected idle passes grow as the 9/10 use rate falls."""
    def predict(self, X):
        return 4.0 * (1.0 - np.clip(X[:, 1], 0, 1)) + 0.1 * X[:, 4]


class LearnedLiveTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        n = 24
        self.routing = np.stack([[[[rng.permutation(128)[:8] for _ in range(48)]] [0] for _ in range(3)] for _ in range(n)]).astype(np.int64)
        self.sc = rng.standard_normal((n, KEYS)).astype(np.float32); self.sn = rng.standard_normal((n, KEYS)).astype(np.float32)
        self.segments = [list(range(0, 12)), list(range(12, 24))]
        self.prior = rng.random(KEYS).astype(np.float32)

    def run_replay(self, cls, setup):
        out = simulate(self.routing, self.segments, capacity=300, eviction_rule='enu', per_segment=True, scheduler_cls=cls, setup=setup,
                       pre_pass=lambda s, row: s.set_pass_inputs(self.sc[row], self.sn[row]))
        return out

    def test_class_swap_matches_replay_subclass_and_restores(self):
        a = self.run_replay(LearnedEvictScheduler, lambda s, i: s.configure_learned((Toy(), Toy()), self.prior))
        seen = {}

        def setup(s, i):
            seen['orig'] = s.__class__
            learned_live.install_class(s, (Toy(), Toy()), self.prior)
            seen['swapped'] = isinstance(s, LearnedEvictMixin)
            seen['sched'] = s
        b = self.run_replay(ResidencyScheduler, setup)
        self.assertEqual(a, b)
        self.assertTrue(seen['swapped'])
        s = seen['sched']; self.assertGreater(s._lrn_stats['victims'], 0)
        learned_live.uninstall(s)
        self.assertIs(s.__class__, seen['orig']); self.assertIsNone(learned_live.diagnostics(s))
        plain = simulate(self.routing, self.segments, capacity=300, eviction_rule='enu', per_segment=True)
        self.assertNotEqual(plain, a)            # the scorer really changes decisions

    def test_fast_victim_equals_reference_full_argmax(self):
        for capacity in (150, 300, 700):
            def run(fast):
                def setup(s, i):
                    s.configure_learned((Toy(), Toy()), self.prior); s.fast_victim = fast
                return simulate(self.routing, self.segments, capacity=capacity, eviction_rule='enu', per_segment=True,
                                scheduler_cls=LearnedEvictScheduler, setup=setup,
                                pre_pass=lambda s, row: s.set_pass_inputs(self.sc[row], self.sn[row]))
            self.assertEqual(run(True), run(False))

    def test_batched_ran_equals_per_layer_updates(self):
        for capacity in (150, 300, 700):
            def run(batched):
                def setup(s, i):
                    s.configure_learned((Toy(), Toy()), self.prior, batched_ran=batched)
                return simulate(self.routing, self.segments, capacity=capacity, eviction_rule='enu', per_segment=True,
                                scheduler_cls=LearnedEvictScheduler, setup=setup,
                                pre_pass=lambda s, row: s.set_pass_inputs(self.sc[row], self.sn[row]))
            self.assertEqual(run(True), run(False))

    def test_ran_pair_matches_update_then_ran(self):
        rng = np.random.default_rng(11)
        h = HistoryState(self.prior); idx_all = np.arange(KEYS)
        for t in range(40):
            sn = rng.standard_normal(KEYS).astype(np.float32)
            pair = h.ran_pair(sn)
            for u in (0, 1):
                g = HistoryState(self.prior); g.__dict__.update({k: (v.copy() if hasattr(v, 'copy') else v) for k, v in h.__dict__.items()})
                used = np.full(KEYS, float(u)); g.update(idx_all, used)
                np.testing.assert_allclose(pair[u * KEYS:(u + 1) * KEYS], g.ran(idx_all, used.astype(np.float32), sn), rtol=1e-6, atol=1e-6)
            h.update(idx_all, (rng.random(KEYS) < 0.2).astype(float)); h.end_pass()

    def test_pass_without_inputs_is_plain_enu(self):
        def setup(s, i):
            learned_live.install_class(s, (Toy(), Toy()), self.prior)
        none = simulate(self.routing, self.segments, capacity=300, eviction_rule='enu', per_segment=True, scheduler_cls=ResidencyScheduler,
                        setup=setup, pre_pass=lambda s, row: s.clear_pass_inputs())
        plain = simulate(self.routing, self.segments, capacity=300, eviction_rule='enu', per_segment=True)
        self.assertEqual(none, plain)

    def test_paged_pool_victim_is_page_restricted_argmax(self):
        # CPU replay cannot run a real paged pool (it needs the async backend). At every victim call of a flat replay, the
        # victim is also chosen with the cache *presenting* two pages (layers 0-23, 24-47): it must be the exact score
        # argmax over the admitted key's page, as the base ENU rule restricts its candidates. The flat choice is returned.
        from collections import OrderedDict
        checked = {'n': 0, 'cross': 0}

        class Checked(LearnedEvictScheduler):
            def _victim(self, *, mandatory):
                flat = super()._victim(mandatory=mandatory)
                if self._victim_for is None or not self._inputs_ok or flat is None:
                    return flat
                page = self._victim_for[0] * 2 // 48
                mask = self.cache.resident_mask.copy()
                for layer, expert in self.locked:
                    mask[layer * 128 + expert] = False
                if self._selected_mask is not None:
                    mask &= ~(self._selected_mask & (self._layer_of >= self.current))
                mask &= (self._layer_of * 2 // 48) == page
                if not mask.any():
                    return flat
                store, saved = self.cache.store, self.metrics['victim_selection_calls']
                self._page_masks = [(self._layer_of * 2 // 48) == p for p in range(2)]
                self.cache.pages = 2; store.page_of = lambda key: key[0] * 2 // 48
                self.cache.page_recency = [OrderedDict((k, t) for k, t in self.cache.recency.items() if k[0] * 2 // 48 == p) for p in range(2)]
                try:
                    v = super()._victim(mandatory=mandatory)
                finally:
                    self.cache.pages = 1; del store.page_of; self.cache.page_recency = None; self._page_masks = None
                    self.metrics['victim_selection_calls'] = saved
                score = self._scores(min(self.current, self.layers - 1))
                assert v is not None and v[0] * 2 // 48 == page, (v, self._victim_for)
                assert int(np.where(mask, score, -np.inf).argmax()) == v[0] * 128 + v[1]
                checked['n'] += 1; checked['cross'] += v != flat
                return flat
        simulate(self.routing, self.segments, capacity=300, eviction_rule='enu', per_segment=True, scheduler_cls=Checked,
                 setup=lambda s, i: s.configure_learned((Toy(), Toy()), self.prior, batched_ran=True),
                 pre_pass=lambda s, row: s.set_pass_inputs(self.sc[row], self.sn[row]))
        self.assertGreater(checked['n'], 100)
        self.assertGreater(checked['cross'], 0)          # the page restriction really changed some choices

if __name__ == '__main__':
    unittest.main()
