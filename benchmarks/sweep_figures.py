"""CPU only: figures for the Dec 11 live sweep, from experiments/sweep_analysis_v1 (summary.json, timeline/).

  .venv/bin/python benchmarks/sweep_figures.py --analysis experiments/sweep_analysis_v1 --out experiments/sweep_analysis_v1/figures
Writes fig1_latency_vs_capacity, fig2_ablation, fig3_time_breakdown (.pdf and .png). Never overwrites an existing directory.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

TOTAL_EXPERTS = 6144
COL = {'demand@lru': '#555555', 'demand@enu': '#0072B2', 'new_ridge@lru': '#E69F00',
       'new_resid@resid_cal_enu_la1': '#D55E00', 'oraclexbel@lru': '#009E73'}
LABEL = {'demand@lru': 'Default (LRU, demand loading)', 'demand@enu': 'ENU eviction only (no draft)',
         'new_ridge@lru': 'Midterm: draft prefetch K=8, LRU', 'new_resid@resid_cal_enu_la1': 'Ours: calibrated admission + ENU + 1-layer window',
         'oraclexbel@lru': 'Oracle + Belady (exact future, incl. host cost)'}
MARK = {'demand@lru': 'o', 'demand@enu': 's', 'new_ridge@lru': '^', 'new_resid@resid_cal_enu_la1': 'D', 'oraclexbel@lru': 'v'}


def save(fig, out, name):
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'{name}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)


def get(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def fig1(rows, out):
    live = get(rows, kind='live', tokens=24)
    slots = sorted({r['slots'] for r in live})
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for mode in COL:
        pts = sorted(get(live, mode=mode), key=lambda r: r['slots'])
        x = [100 * r['slots'] / TOTAL_EXPERTS for r in pts]
        ax[0].errorbar(x, [r['mean_latency_ms'] / 1000 for r in pts], marker=MARK[mode], color=COL[mode], label=LABEL[mode], ms=5, lw=1.4)
        if mode != 'demand@lru':
            lo = [r['ratio'] - r['ci_lo'] for r in pts]; hi = [r['ci_hi'] - r['ratio'] for r in pts]
            ax[1].errorbar(x, [r['ratio'] for r in pts], yerr=[lo, hi], marker=MARK[mode], color=COL[mode], ms=5, lw=1.4, capsize=2)
    ax[1].axhline(1.0, color=COL['demand@lru'], lw=1, ls='--')
    for a in ax:
        a.set_xscale('log', base=2); a.set_xticks([100 * s / TOTAL_EXPERTS for s in slots])
        a.set_xticklabels([f'{100 * s / TOTAL_EXPERTS:.0f}%' if s / TOTAL_EXPERTS > .015 else f'{100 * s / TOTAL_EXPERTS:.1f}%' for s in slots])
        a.set_xlabel('GPU expert cache (share of all 6,144 experts)'); a.grid(alpha=.25)
    ax[0].set_ylabel('End-to-end request latency (s), 24 tokens'); ax[1].set_ylabel('Latency ratio vs default (lower is faster)')
    ax[0].set_title('(a) Absolute latency'); ax[1].set_title('(b) Paired ratio to default, 95% bootstrap CI')
    ax[0].legend(fontsize=7.5, frameon=False, loc='lower left')
    fig.text(.5, -.02, 'Live L40S, batch 1, 10 prompts x 3 repetitions, cold cache per request. 1,984 and 2,976 slots are paged pools (2x992, 3x992).',
             ha='center', fontsize=7.5)
    save(fig, out, 'fig1_latency_vs_capacity')


def fig2(rows, out):
    ladder = [('new_resid@lru', 'Draft K=8 (residual head, LRU)'), ('new_resid@resid_cal', '+ calibrated admission'),
              ('new_resid@resid_cal_enu', '+ ENU eviction'), ('new_resid@resid_cal_enu_la1', '+ 1-layer window (ours)'),
              ('new_ridge@cal_enu_la1', 'Ours with the Ridge head')]
    caps = sorted({r['slots'] for r in rows if r['kind'] == 'live' and r['mode'] == 'new_resid@resid_cal'})
    fig, axes = plt.subplots(1, len(caps), figsize=(4.0 * len(caps) + 2.2, 3.6), sharey=True)
    y = np.arange(len(ladder))[::-1]
    for ax, s in zip(axes, caps):
        pts = {r['mode']: r for r in get(rows, kind='live', tokens=24, slots=s)}
        for yi, (m, name) in zip(y, ladder):
            r = pts[m]
            color = '#999999' if 'ridge' in m else COL['new_resid@resid_cal_enu_la1']
            ax.errorbar(r['ratio'], yi, xerr=[[r['ratio'] - r['ci_lo']], [r['ci_hi'] - r['ratio']]], fmt='o' if 'ridge' in m else 'D',
                        color=color, capsize=3, ms=5)
        for m, c, ls, lab in (('demand@enu', COL['demand@enu'], '--', 'ENU only'), ('oraclexbel@lru', COL['oraclexbel@lru'], ':', 'oracle')):
            ax.axvline(pts[m]['ratio'], color=c, ls=ls, lw=1.3, label=lab)
        ax.axvline(1.0, color=COL['demand@lru'], lw=1, alpha=.5, label='default')
        ax.set_title(f'{100 * s / TOTAL_EXPERTS:.0f}% of experts ({s} slots)', fontsize=10); ax.grid(alpha=.25, axis='x')
        ax.set_xlabel('Latency ratio vs default (95% CI)')
        if s == caps[0]:
            ax.set_yticks(y); ax.set_yticklabels([n for _, n in ladder], fontsize=8.5)
            ax.legend(fontsize=7.5, frameon=False, loc='lower left')
    fig.tight_layout()
    save(fig, out, 'fig2_ablation')


def fig3(analysis, out):
    caps = [61, 246, 983, 2976]
    modes = ['demand@lru', 'demand@enu', 'new_resid@resid_cal_enu_la1', 'oraclexbel@lru']
    names = {'demand@lru': 'Default', 'demand@enu': 'ENU', 'new_resid@resid_cal_enu_la1': 'Ours', 'oraclexbel@lru': 'Oracle'}
    fig, axes = plt.subplots(1, len(caps), figsize=(3.6 * len(caps), 4), sharey=False)
    for ax, s in zip(axes, caps):
        summary = json.load(open(analysis / 'timeline' / f'slots{s}' / 'timeline_summary.json'))
        by_mode = {k.split('|')[1]: v for k, v in summary.items()}
        stall = [by_mode[m]['stall_ms'] / 1000 for m in modes]
        mgmt = [by_mode[m]['management_ms'] / 1000 for m in modes]
        base = [(by_mode[m]['latency_ms'] - by_mode[m]['stall_ms'] - by_mode[m]['management_ms']) / 1000 for m in modes]
        x = np.arange(len(modes))
        ax.bar(x, base, color='#56B4E9', label='GPU compute and unavoidable work')
        ax.bar(x, mgmt, bottom=base, color='#CC79A7', label='Host planning / transfer dispatch')
        ax.bar(x, stall, bottom=np.array(base) + np.array(mgmt), color='#D55E00', label='Waiting for expert transfers')
        ax.set_xticks(x); ax.set_xticklabels([names[m] for m in modes], fontsize=9)
        ax.set_title(f'{100 * s / TOTAL_EXPERTS:.0f}% of experts ({s} slots)', fontsize=10); ax.grid(alpha=.25, axis='y')
        if s == caps[0]: ax.set_ylabel('Mean time per request (s), 24 tokens')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(.5, -.06))
    fig.text(.5, -.11, 'Timeline-profiled requests (5 prompts per mode); profiler overhead about 0.3%.', ha='center', fontsize=7.5)
    fig.tight_layout()
    save(fig, out, 'fig3_time_breakdown')


def fig4(rows, replay_dir, out):
    """Live ratio (y) against the replay's modeled-time ratio (x) at the same slot counts; points on the diagonal agree."""
    rep = json.load(open(replay_dir / 'residency.json'))
    by = {(r['policy'], r['capacity']): r['model_ms_vs_demand'] for r in rep}
    pairs = [('demand@enu', 'demand+enu', 'ENU only', COL['demand@enu'], 's'),
             ('new_resid@lru', 'ridge K=8', 'Draft K=8, residual head, LRU', COL['new_ridge@lru'], '^'),
             ('new_resid@resid_cal_enu_la1', 'adaptive(m=0.0,v=0.1,la=1) +enu', 'Ours', COL['new_resid@resid_cal_enu_la1'], 'D')]
    fig, ax = plt.subplots(figsize=(4.8, 4.6))
    lim = [.55, 1.05]
    ax.plot(lim, lim, color='#999999', lw=1, ls='--')
    for live_mode, rep_name, label, color, mk in pairs:
        pts = [(by[(rep_name, r['slots'])], r['ratio'], r['slots']) for r in get(rows, kind='live', tokens=24, mode=live_mode) if (rep_name, r['slots']) in by]
        paged = [q for q in pts if q[2] > 1023]; flat = [q for q in pts if q[2] <= 1023]
        ax.scatter([q[0] for q in flat], [q[1] for q in flat], marker=mk, color=color, s=34, label=label)
        ax.scatter([q[0] for q in paged], [q[1] for q in paged], marker=mk, facecolors='none', edgecolors=color, s=34)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal'); ax.grid(alpha=.25)
    ax.set_xlabel('Replay: modeled time ratio vs default'); ax.set_ylabel('Live: measured latency ratio vs default')
    ax.legend(fontsize=7.5, frameon=False, loc='upper left'); ax.set_title('Replay predicts the ordering, not the size', fontsize=10)
    fig.text(.5, -.02, 'Open markers: paged live pools (1,984 and 2,976 slots) vs a flat-pool replay.', ha='center', fontsize=7.5)
    save(fig, out, 'fig4_replay_vs_live')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--analysis', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--replay', type=Path, default=None, help='policy replay output dir (residency.json) for fig4')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    rows = json.load(open(a.analysis / 'summary.json'))
    fig1(rows, a.out); fig2(rows, a.out); fig3(a.analysis, a.out)
    if a.replay: fig4(rows, a.replay, a.out)
    print('wrote', sorted(x.name for x in a.out.iterdir()))


if __name__ == '__main__':
    main()
