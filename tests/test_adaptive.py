"""CPU-only gates for the opt-in adaptive scheduler (residency/adaptive.py) and its fitting code."""
import unittest

import numpy as np

from baselines.policy.fit import cross_fit_folds, fit_reuse_table, reliability
from baselines.spice.simulate import simulate
from residency.adaptive import NEVER, AdaptiveConfig, Calibrator, age_bucket
from tests.test_spice_baselines import chained_routing, random_routing

CAL = Calibrator([0, 1], [0, 1])


def config(**kw):
    return AdaptiveConfig(CAL, (0.5,) * (NEVER + 1), **kw)


def run(routing, scores, capacity=32, **kw):
    segments = [[0, 1, 2], [3, 4, 5]]
    return simulate(routing, segments, capacity=capacity, pass_scores=scores, **kw)


class CalibratorTests(unittest.TestCase):
    def test_fits_a_monotone_map_and_recovers_probabilities(self):
        rng = np.random.default_rng(0)
        score = rng.random(200000)
        hit = rng.random(200000) < score ** 2                    # true P = score^2
        cal = Calibrator.fit(score, hit, bins=64)
        self.assertTrue((np.diff(cal.y) >= -1e-12).all() and (np.diff(cal.x) > 0).all())
        for s in (0.3, 0.6, 0.9):
            self.assertAlmostEqual(float(cal(s)), s ** 2, delta=0.03)
        self.assertLess(reliability(cal, score, hit)[0], 0.02)
        self.assertEqual(float(cal(-5)), float(cal(cal.x[0])))     # clamps

    def test_json_round_trip(self):
        c = config(margin=0.1, lookahead=3, controller=dict(target=.9, eta=.1, margin_min=-.1, margin_max=.2))
        d = AdaptiveConfig.from_json(c.to_json())
        self.assertEqual((d.margin, d.lookahead, d.controller['target']), (0.1, 3, 0.9))
        self.assertEqual(float(d.calibrator(0.25)), 0.25)

    def test_age_buckets(self):
        self.assertEqual([age_bucket(a) for a in (1, 2, 3, 4, 5, 6, 9, 10, 99)], [0, 1, 2, 3, 3, 4, 4, 5, 5])
        self.assertEqual(age_bucket(None), NEVER)


class ReuseTests(unittest.TestCase):
    def test_table_on_a_known_pattern(self):
        # Expert (l, 0..7) used every pass, nothing else ever: age 1 -> reused always; never -> first use only.
        routing = np.zeros((4, 3, 48, 8), np.uint8)
        routing[:] = np.arange(8)
        table, counts = fit_reuse_table(routing, [[0, 1, 2, 3]])
        self.assertAlmostEqual(table[0], 1.0)                    # age 1 bucket: always used
        self.assertEqual(counts['used'][NEVER], 48 * 8)           # the 8 routed experts per layer, first use
        # never-used experts are counted at every step: 6144 at step 0, then 48*120 for steps 1-3
        self.assertAlmostEqual(table[NEVER], 384 / (6144 + 3 * 5760))

    def test_folds_alternate(self):
        self.assertEqual(cross_fit_folds([[0]] * 5).tolist(), [0, 1, 0, 1, 0])


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.routing = random_routing(6, seed=3)
        self.scores = np.random.default_rng(1).random((6, 48, 128)).astype(np.float32)

    def test_permissive_config_equals_default_scheduler(self):
        keys = ('hits', 'misses', 'mandatory_loads', 'speculative_loads', 'speculative_used')
        for capacity in (16, 64):
            a = run(self.routing, self.scores, capacity)
            b = run(self.routing, self.scores, capacity, adaptive=config(cost_ratio=-10.0))
            self.assertEqual([a[k] for k in keys], [b[k] for k in keys])

    def test_stricter_threshold_never_adds_prefetches(self):
        loose = run(self.routing, self.scores, adaptive=config(cost_ratio=0.2))['speculative_loads']
        strict = run(self.routing, self.scores, adaptive=config(cost_ratio=0.9))['speculative_loads']
        none = run(self.routing, self.scores, adaptive=config(cost_ratio=1.1))['speculative_loads']
        self.assertGreaterEqual(loose, strict); self.assertEqual(none, 0)
        self.assertGreater(loose, 0)

    def test_perfect_predictions_survive_a_strict_threshold(self):
        routing = chained_routing(6, seed=0)
        scores = np.zeros((6, 48, 128), np.float32)
        for r in range(6):
            for layer in range(48):
                scores[r, layer, routing[r, :, layer].ravel()] = 1.0
        r = run(routing, scores, 64, adaptive=config(cost_ratio=0.88))
        self.assertGreater(r['speculative_loads'], 0)
        self.assertEqual(r['speculative_used'], r['speculative_loads'])

    def test_lookahead_override_and_demand_pass(self):
        base = run(self.routing, self.scores, 64, adaptive=config(cost_ratio=-10.0))
        short = run(self.routing, self.scores, 64, adaptive=config(cost_ratio=-10.0, lookahead=1))
        self.assertNotEqual(base['speculative_loads'], short['speculative_loads'])
        demand = simulate(self.routing, [[0, 1, 2]], capacity=64, adaptive=config())      # no scores
        self.assertEqual(demand['speculative_loads'], 0)

    def test_controller_moves_the_margin_toward_the_target(self):
        import residency.adaptive as ad
        captured = []
        real = ad.install
        ad.install = lambda scheduler, cfg: captured.append(real(scheduler, cfg)) or captured[-1]
        try:
            def cfg(target):
                return config(cost_ratio=-10.0, controller=dict(target=target, eta=0.5, margin_min=-1, margin_max=1,
                                                                smoothing=0.0, min_loads=1))
            run(self.routing, self.scores, 64, adaptive=cfg(0.99))     # random scores: precision is far below 0.99
            tightened = [st.margin for st in captured]
            captured.clear()
            run(self.routing, self.scores, 64, adaptive=cfg(0.0))      # target 0: precision is above it
            loosened = [st.margin for st in captured]
        finally:
            ad.install = real
        self.assertTrue(all(m > 0 for m in tightened), tightened)
        self.assertTrue(all(m < 0 for m in loosened), loosened)

    def test_enu_built_scheduler_can_run_lru_exactly(self):
        # A scheduler constructed for ENU, switched to LRU per request, must equal a plain LRU scheduler.
        keys = ('hits', 'misses', 'mandatory_loads', 'speculative_loads', 'speculative_used')
        plain = run(self.routing, self.scores, 32)
        switched = run(self.routing, self.scores, 32, eviction_rule='enu',
                       adaptive=config(admission=False, eviction_rule='lru'))
        self.assertEqual([plain[k] for k in keys], [switched[k] for k in keys])
        with self.assertRaises(RuntimeError):       # 'enu' on a scheduler built without it
            run(self.routing, self.scores, 32, adaptive=config(admission=False, eviction_rule='enu'))

    def test_uninstall_restores_rule_and_lookahead(self):
        from residency.adaptive import install, uninstall
        from baselines.spice.simulate import LayerAheadScheduler, _store
        from residency.cache import ExpertCache
        s = LayerAheadScheduler(ExpertCache(_store(16)), layers=48, experts=128)
        install(s, config(lookahead=2, eviction_rule='lru'))
        self.assertEqual(s.lookahead, 2)
        uninstall(s)
        self.assertEqual((s.lookahead, s.eviction_rule), (4, 'lru'))

    def test_install_twice_and_uninstall(self):
        from residency.adaptive import install, uninstall
        from baselines.spice.simulate import LayerAheadScheduler, _store
        from residency.cache import ExpertCache
        s = LayerAheadScheduler(ExpertCache(_store(16)), layers=48, experts=128)
        install(s, config())
        with self.assertRaises(RuntimeError): install(s, config())
        uninstall(s)
        self.assertFalse(any(k in s.__dict__ for k in ('_advance', 'begin_pass', 'end_pass', 'ensure_experts', '_ad')))
        install(s, config())
        s.prefetch_rate = 1
        uninstall(s)
        with self.assertRaises(RuntimeError): install(s, config())


if __name__ == '__main__':
    unittest.main()
