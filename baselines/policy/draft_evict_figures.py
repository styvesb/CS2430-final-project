"""Figures for the draft-informed eviction study (CPU). Usage:

  .venv/bin/python -m baselines.policy.draft_evict_figures --runs <dir> [<dir> ...] --out docs/results/figures/draft_evict_v1 [--tag validation]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .draft_evict_analyze import boot_ratio, per_request

BELADY = Path('experiments/sweep_belady_bound_v1')      # validation split; --belady-dir for another split
STYLE = {'enu': ('ENU (no draft)', '#888888', 'o', '-'),
         'ours': ('Deployed (ENU + calibrated admission)', '#1f77b4', 's', '-'),
         'ours+p_stack+q_next': ('+ draft in eviction rule (formula)', '#2ca02c', '^', '-'),
         'ours+lrnh(4)': ('+ learned idle-time scorer', '#d62728', 'D', '-'),
         'enu+p_orc+q_orc': ('Oracle p, q inside ENU formula (diagnostic)', '#9467bd', 'x', '--')}


def load(runs):
    rows = []
    for d in runs:
        have = {(r['policy'], r['capacity']) for r in rows}
        rows += [r for r in json.loads((Path(d) / 'residency.json').read_text()) if (r['policy'], r['capacity']) not in have]
    return rows


def get(rows, policy, cap):
    return next((r for r in rows if r['policy'] == policy and r['capacity'] == cap), None)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--runs', nargs='+', required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--tag', default='validation'); ap.add_argument('--belady-dir', type=Path, default=None); ap.add_argument('--bounds', action='store_true', help='draw Belady bounds (validation split only)')
    args = ap.parse_args(argv)
    global BELADY
    BELADY = args.belady_dir or BELADY
    rows = load(args.runs); caps = sorted({r['capacity'] for r in rows}); args.out.mkdir(parents=True, exist_ok=True)
    pct = [c / 6144 * 100 for c in caps]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for name, (label, color, marker, ls) in STYLE.items():
        pts = []
        for c in caps:
            a, b = get(rows, name, c), get(rows, 'ours', c)
            if a is None or b is None:
                pts.append((np.nan,) * 3); continue
            pts.append(boot_ratio(per_request(a, c)[0], per_request(b, c)[0]))
        if all(np.isnan(p[0]) for p in pts):
            continue
        p = np.array(pts)
        ax.plot(pct, p[:, 0], color=color, marker=marker, ls=ls, ms=4, lw=1.4, label=label)
        ax.fill_between(pct, p[:, 1], p[:, 2], color=color, alpha=0.15, lw=0)
    if args.bounds:
        bd, bh = [], []
        for c in caps:
            b = json.loads((BELADY / f'cap{c}.json').read_text()); o = get(rows, 'ours', c)['model_ms']
            bd.append(b['model_ms_if_all_demand'] / o); bh.append(b['model_ms_if_all_hidden_prefetch'] / o)
        ax.plot(pct, bd, color='black', ls=':', lw=1.2, label='Belady bound, demand loads')
        ax.plot(pct, bh, color='black', ls='-.', lw=1.2, label='Belady bound, every load a prefetch')
    ax.axhline(1.0, color='#1f77b4', lw=0.6, alpha=0.5)
    ax.set_xscale('log'); ax.set_xticks(pct); ax.set_xticklabels([f'{p:.0f}' if p >= 2 else f'{p:.1f}' for p in pct])
    ax.set_xlabel('GPU expert cache (% of 6,144 experts)'); ax.set_ylabel('Modeled time vs deployed policy (lower = better)', fontsize=8)
    ax.legend(fontsize=6.5, frameon=False); fig.tight_layout()
    fig.savefig(args.out / f'fig_time_vs_cache_{args.tag}.png', dpi=200); fig.savefig(args.out / f'fig_time_vs_cache_{args.tag}.pdf'); plt.close(fig)
    if args.bounds:
        fig, ax = plt.subplots(figsize=(5.6, 3.2)); width = 0.38; x = np.arange(len(caps))
        for k, (name, color) in enumerate((('ours+p_stack+q_next', '#2ca02c'), ('ours+lrnh(4)', '#d62728'))):
            vals = []
            for c in caps:
                b = json.loads((BELADY / f'cap{c}.json').read_text()); o = get(rows, 'ours', c)['model_ms']; n = get(rows, name, c)['model_ms']
                vals.append(100 * (o - n) / (o - b['model_ms_if_all_hidden_prefetch']))
            ax.bar(x + (k - 0.5) * width, vals, width, color=color, label=STYLE[name][0])
        ax.set_xticks(x); ax.set_xticklabels([f'{p:.0f}' if p >= 2 else f'{p:.1f}' for p in pct]); ax.axhline(0, color='black', lw=0.6)
        ax.set_xlabel('GPU expert cache (% of experts)'); ax.set_ylabel('Gap to Belady bound closed (%)')
        ax.legend(fontsize=7, frameon=False); fig.tight_layout()
        fig.savefig(args.out / f'fig_gap_closed_{args.tag}.png', dpi=200); fig.savefig(args.out / f'fig_gap_closed_{args.tag}.pdf'); plt.close(fig)
    print('wrote figures to', args.out)


if __name__ == '__main__':
    main()
