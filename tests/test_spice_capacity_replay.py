"""CPU-only gate for the SPICE capacity replay: SPICE layer-ahead predictions combined with ENU eviction (synthetic)."""
import os
import unittest

import numpy as np

from baselines.spice.predictors import LayerPrior, PrecomputedLayerAhead, oracle_scores
from baselines.spice.simulate import simulate
from tests.test_spice_baselines import chained_routing


class CapacityReplayTests(unittest.TestCase):
    def test_spice_with_enu_runs_and_leaves_environment_clean(self):
        routing = chained_routing(6)
        n = len(routing)
        scores = np.zeros((n, 47, 2, 128), np.float16)
        for a in range(47):
            for h in (1, 2):
                if a + h < 48:
                    scores[:, a, h - 1] = oracle_scores(routing)[:, a + h]
        draft = PrecomputedLayerAhead(scores, np.ones((n, 47, 2), np.float32))
        prior = LayerPrior().fit(routing).pass_scores(n)
        segments = [list(range(3)), list(range(3, 6))]
        base = dict(capacity=64, pass_scores=prior, layer_ahead=draft, l_min=1, tau=0.7)
        demand = simulate(routing, segments, capacity=64)
        lru = simulate(routing, segments, **base)
        enu = simulate(routing, segments, eviction_rule='enu', **base)
        self.assertNotIn('VPR_EVICTION_RULE', os.environ)
        self.assertEqual(lru['passes'], enu['passes'])
        self.assertGreater(lru['speculative_loads'], 0)
        self.assertGreater(enu['speculative_loads'], 0)
        for r in (lru, enu):                       # perfect layer-ahead predictions never add mandatory loads
            self.assertLessEqual(r['mandatory_loads'], demand['mandatory_loads'])


if __name__ == '__main__':
    unittest.main()
