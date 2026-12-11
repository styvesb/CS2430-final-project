"""Bootstrap intervals over requests for replay results written by baselines.policy.replay (per-segment loads).

Statistic: modeled time of a policy divided by LRU demand's, aggregated over requests resampled with replacement
(a request = all its contiguous segments, here one segment per request in practice). Cost coefficients as the replay.
"""
import json
import sys
from pathlib import Path

import numpy as np

from baselines.spice.simulate import COST_MODEL_MS


def intervals(result_dir, draws=5000, seed=0):
    rows = json.loads((Path(result_dir) / 'residency.json').read_text())
    rng = np.random.default_rng(seed)
    out = []
    for cap in sorted({r['capacity'] for r in rows}):
        miss, pre = COST_MODEL_MS.get(cap, COST_MODEL_MS[64])
        demand = next(r for r in rows if r['policy'] == 'demand' and r['capacity'] == cap)
        d = np.array([a * miss + b * pre for a, b, _ in demand['segment_loads']])
        n = len(d); idx = rng.integers(0, n, (draws, n))
        for r in (x for x in rows if x['capacity'] == cap):
            t = np.array([a * miss + b * pre for a, b, _ in r['segment_loads']])
            ratio = t[idx].sum(1) / d[idx].sum(1)
            out.append(dict(capacity=cap, policy=r['policy'], ratio=float(t.sum() / d.sum()),
                            lo=float(np.percentile(ratio, 2.5)), hi=float(np.percentile(ratio, 97.5)),
                            faster_requests=int((t < d).sum()), requests=n))
    return out


def paired(result_dir, a, b, capacity, draws=5000, seed=0):
    """CI of time(a)/time(b) at one capacity (paired by request)."""
    rows = json.loads((Path(result_dir) / 'residency.json').read_text())
    miss, pre = COST_MODEL_MS.get(capacity, COST_MODEL_MS[64])
    t = {x['policy']: np.array([p * miss + q * pre for p, q, _ in x['segment_loads']])
         for x in rows if x['capacity'] == capacity and x['policy'] in (a, b)}
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(t[a]), (draws, len(t[a])))
    ratio = t[a][idx].sum(1) / t[b][idx].sum(1)
    return float(t[a].sum() / t[b].sum()), float(np.percentile(ratio, 2.5)), float(np.percentile(ratio, 97.5))


if __name__ == '__main__':
    for r in intervals(sys.argv[1]):
        print(f"S={r['capacity']:>4} {r['policy']:34s} {r['ratio']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] "
              f"faster on {r['faster_requests']}/{r['requests']} requests")
