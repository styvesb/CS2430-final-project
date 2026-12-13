"""Paired request-bootstrap summary of a draft_evict_study run: modeled time and loads relative to a reference policy.

  .venv/bin/python -m baselines.policy.draft_evict_analyze experiments/draft_evict_v1/<run> --refs demand,enu,ours
"""
import argparse
import json
from pathlib import Path

import numpy as np

from baselines.spice.simulate import COST_MODEL_MS


def per_request(row, capacity):
    miss, pre = COST_MODEL_MS.get(capacity, COST_MODEL_MS[64])
    seg = np.asarray(row['segment_loads'], float)          # (segment, [mandatory, speculative, passes])
    return miss * seg[:, 0] + pre * seg[:, 1], seg[:, 0] + seg[:, 1], seg[:, 2]


def boot_ratio(a, b, n=10000, seed=2430):
    """Ratio of sums a/b with a request bootstrap; returns (point, lo, hi)."""
    rng = np.random.default_rng(seed); m = len(a)
    idx = rng.integers(0, m, size=(n, m))
    r = a[idx].sum(1) / b[idx].sum(1)
    return float(a.sum() / b.sum()), float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('run', type=Path, nargs='+', help='run directories; rows of later runs are appended (same validation segments)'); ap.add_argument('--refs', default='demand,enu,ours')
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args(argv)
    rows = []
    for d in args.run:
        have = {(r['policy'], r['capacity']) for r in rows}
        rows += [r for r in json.loads((d / 'residency.json').read_text()) if (r['policy'], r['capacity']) not in have]
    caps = sorted({r['capacity'] for r in rows}); names = list(dict.fromkeys(r['policy'] for r in rows))
    refs = [x for x in args.refs.split(',') if x in names]
    lines = []
    for ref in refs:
        lines.append(f'\n### Modeled time and loads relative to `{ref}` (ratio, 95% request-bootstrap CI; <1 is better)\n')
        lines.append('| policy | ' + ' | '.join(f'{c} slots (time / loads)' for c in caps) + ' |'); lines.append('|---|' + '---|' * len(caps))
        for name in names:
            cells = []
            for c in caps:
                a = next((r for r in rows if r['policy'] == name and r['capacity'] == c), None); b = next((r for r in rows if r['policy'] == ref and r['capacity'] == c), None)
                if a is None or b is None: cells.append('-'); continue
                ta, la, _ = per_request(a, c); tb, lb, _ = per_request(b, c)
                t = boot_ratio(ta, tb); l = boot_ratio(la, lb)
                cells.append(f'{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}] / {l[0]:.3f}')
            lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    text = '\n'.join(lines)
    print(text)
    (args.out or args.run[-1] / 'summary.md').write_text(text + '\n')


if __name__ == '__main__':
    main()
