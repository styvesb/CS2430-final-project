import unittest

import numpy as np

from baselines.policy.draft_evict import DraftEvictScheduler
from baselines.policy.next_pass import history_features
from baselines.spice.simulate import simulate


def routing(n, seed=1):
    rng = np.random.default_rng(seed)
    hot = rng.permutation(128)[:24]
    out = np.empty((n, 3, 48, 8), np.uint8)
    for i in range(n):
        for t in range(3):
            for l in range(48):
                pool = np.concatenate([rng.choice(hot, 5, replace=False), rng.choice(128, 20, replace=False)])
                out[i, t, l] = rng.choice(np.unique(pool), 8, replace=False)
    return out


def run(r, **kw):
    return simulate(r, [list(range(len(r)))], capacity=150, eviction_rule='enu', **kw)


class DraftEvictTests(unittest.TestCase):
    def test_formula_with_p_equal_q_equal_rate_matches_enu(self):
        r = routing(14)
        base = run(r)
        sched = run(r, scheduler_cls=DraftEvictScheduler, setup=lambda s, i: s.configure(protect=(2.0, 1)))   # formula path, no draft input
        assert base['loads'] == sched['loads'] and base['mandatory_loads'] == sched['mandatory_loads']


    def test_oracle_next_pass_signal_does_not_break_and_helps(self):
        r = routing(14)
        n = len(r)
        occ = np.zeros((n, 48, 128), bool)
        for i in range(n):
            for l in range(48):
                occ[i, l, r[i, :, l].ravel()] = True
        s_orc = np.full((n, 6144), -30.0, np.float32)
        s_orc[:-1] = np.where(occ[1:].reshape(n - 1, -1), 30.0, -30.0)
        base = run(r)
        orc = run(r, scheduler_cls=DraftEvictScheduler,
                  setup=lambda s, i: s.configure(q_weights=[0, 1, 0, 0, 0]),
                  pre_pass=lambda s, row: s.set_pass_inputs(occ[row].reshape(-1).astype(np.float32), s_orc[row]))
        assert orc['loads'] <= base['loads']


    def test_history_features_match_decay_definition(self):
        occ = np.zeros((3, 48, 128), bool); occ[0, 0, 5] = True; occ[1, 0, 5] = True
        rate, last = history_features(occ, [[0, 1, 2]])
        k = 5
        prior = 16.3 / 128
        assert abs(rate[0, k] - prior) < 1e-6 and last[0, k] == 0
        assert last[1, k] == 1 and last[2, k] == 1
        assert abs(rate[1, k] - (1 + 2 * prior) / (1 + 2)) < 1e-5
        assert abs(rate[2, k] - (0.9 + 1 + 2 * prior) / (0.9 + 1 + 2)) < 1e-5


if __name__ == '__main__':
    unittest.main()
