"""CPU only: paper figures for the final report. Run from the repository root:

  .venv/bin/python reports/final/make_figures.py --analysis experiments/sweep_analysis_v2 [--spice <json>] [--hitrate ...]

Reads the live sweep analysis (summary.json, timeline/) and optional replay outputs; writes PDFs into reports/final/figures/
(overwrites the figure files it owns, nothing else).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = Path('reports/final/figures')
TOTAL = 6144
ADM = 'new_resid@resid_cal_enu_la1'            # calibrated admission + ENU eviction (no learned eviction)
OURS = ADM + '+lrn'                              # ours: calibrated admission + learned draft-informed eviction
REPLAY_OURS, REPLAY_ADM = 'ours+lrnh(4)', 'adaptive(m=0.0,v=0.1,la=1) +enu'
C = {'demand@lru': '#555555', 'demand@enu': '#0072B2', 'new_ridge@lru': '#E69F00', ADM: '#CC79A7',
     OURS: '#D55E00', 'oraclexbel@lru': '#009E73', 'spice': '#56B4E9'}
NAME = {'demand@lru': 'Default (LRU)', 'demand@enu': 'ENU only (no draft)', 'new_ridge@lru': 'Draft top-8, LRU', ADM: 'Admission + ENU',
        OURS: 'Ours', 'oraclexbel@lru': 'Oracle + Belady', 'spice': 'SPICE-style (replay-projected)'}
MK = {'demand@lru': 'o', 'demand@enu': 's', 'new_ridge@lru': '^', ADM: 'd', OURS: 'D', 'oraclexbel@lru': 'v', 'spice': 'P'}
plt.rcParams.update({'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5, 'legend.fontsize': 6.5, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(OUT / f'{name}.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def get(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def pct(s):
    return 100 * s / TOTAL


def xticks(ax, slots):
    ax.set_xscale('log', base=2)
    major = {61: '1', 123: '2', 246: '4', 492: '8', 983: '16', 1984: '32', 2976: '48'}
    ax.set_xticks([pct(s) for s in slots])
    ax.set_xticklabels([major.get(s, '') for s in slots])
    ax.minorticks_off()
    ax.set_xlabel('GPU expert cache (% of all 6,144 experts)')
    ax.grid(alpha=.25, lw=.5)


def spice_projection(rows, replay_rows, spice):
    """Project SPICE's replay ratio onto the live axis.

    live gain = replay gain x g(S), where g(S) is the live/replay gain ratio measured for our own policy at that S
    (replay ratio from experiments/sweep_replay_validation_v1; SPICE's replay ratio from `spice` {slots: ratio})."""
    out = {}
    by = {(r['policy'], r['capacity']): r['model_ms_vs_demand'] for r in replay_rows}
    ours_name = REPLAY_OURS
    for s, rr in spice.items():
        s = int(s)
        live = get(rows, kind='live', tokens=24, slots=s, mode=OURS)
        if not live or (ours_name, s) not in by:
            continue
        g = (1 - live[0]['ratio']) / max(1e-9, 1 - by[(ours_name, s)])
        out[s] = 1 - (1 - rr) * g
    return out


def fig_main(rows, spice_proj):
    live = get(rows, kind='live', tokens=24)
    slots = sorted({r['slots'] for r in live})
    modes = ['demand@lru', 'new_ridge@lru', 'demand@enu', OURS, 'oraclexbel@lru']
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.1))
    for m in modes:
        pts = sorted(get(live, mode=m), key=lambda r: r['slots'])
        if not pts:
            continue
        x = [pct(r['slots']) for r in pts]
        lw = 1.8 if m == OURS else 1.1
        ls = ':' if m == 'oraclexbel@lru' else '-'
        ax[0].plot(x, [r['mean_latency_ms'] / 1000 for r in pts], marker=MK[m], color=C[m], label=NAME[m], ms=3.5, lw=lw, ls=ls)
        if m != 'demand@lru':
            lo = [r['ratio'] - r['ci_lo'] for r in pts]; hi = [r['ci_hi'] - r['ratio'] for r in pts]
            ax[1].errorbar(x, [r['ratio'] for r in pts], yerr=[lo, hi], marker=MK[m], color=C[m], ms=3.5, lw=lw, ls=ls, capsize=1.5, elinewidth=.7)
    if spice_proj:
        xs = sorted(spice_proj)
        ax[1].plot([pct(s) for s in xs], [spice_proj[s] for s in xs], marker=MK['spice'], color=C['spice'], ms=3.5, lw=1.1, ls='--', label=NAME['spice'])
    ax[1].axhline(1.0, color=C['demand@lru'], lw=.8, ls='--')
    best = min(get(live, mode=OURS), key=lambda r: r['ratio'])
    ax[1].annotate(f"best: {100 * (1 - best['ratio']):.0f}% faster\nat {pct(best['slots']):.0f}% resident", (pct(best['slots']), best['ratio']),
                   xytext=(1.1, .66), fontsize=6.5, arrowprops=dict(arrowstyle='-', lw=.6, color='#D55E00'))
    for a in ax:
        xticks(a, slots)
    ax[0].set_ylabel('Request latency (s), 24 tokens'); ax[1].set_ylabel('Latency ratio to default (lower is faster)')
    ax[0].set_title('(a) Absolute latency'); ax[1].set_title('(b) Paired ratio, 95% CI')
    h, l = ax[0].get_legend_handles_labels()
    if spice_proj:
        h2, l2 = ax[1].get_legend_handles_labels(); h += h2[-1:]; l += l2[-1:]
    fig.legend(h, l, loc='lower center', ncol=6, frameon=False, bbox_to_anchor=(.5, -.09), columnspacing=1.0, handletextpad=.4)
    fig.tight_layout(w_pad=1.5)
    save(fig, 'fig_main')


def fig_ablation(rows):
    """Grouped horizontal bars: % faster than the default for each ablation step (top, cumulative) and reference (shaded)."""
    ladder = [('new_resid@lru', 'Draft top-8, LRU'), ('new_resid@resid_cal', '+ calibrated admission'),
              ('new_resid@resid_cal_enu', '+ ENU eviction'), (ADM, '+ 1-layer window'), (OURS, '+ learned eviction = ours')]
    refs = [('demand@enu', 'ENU only (no draft)'), ('new_ridge@cal_enu_la1', 'Adm. + ENU, ridge head'), ('oraclexbel@lru', 'Oracle + Belady')]
    items = ladder + refs
    caps = [s for s in (123, 492, 1984) if get(rows, kind='live', tokens=24, slots=s, mode='new_resid@resid_cal')]
    cols = {123: '#9ecae1', 492: '#D55E00', 1984: '#4a4a4a'}
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    n, h = len(items), .26
    y = np.arange(n)[::-1].astype(float)
    y[len(ladder):] -= .5                                   # gap between ablation steps and references
    ax.axhspan(y[-1] - .55, y[len(ladder)] + .55, color='#f0f0f0', zorder=0)
    for j, s in enumerate(caps):
        pts = {r['mode']: r for r in get(rows, kind='live', tokens=24, slots=s)}
        v = np.array([100 * (1 - pts[m]['ratio']) for m, _ in items])
        lo = np.array([100 * (1 - pts[m]['ci_hi']) for m, _ in items]); hi = np.array([100 * (1 - pts[m]['ci_lo']) for m, _ in items])
        yy = y + (1 - j) * h
        ax.barh(yy, v, height=h, color=cols[s], label=f'{pct(s):.0f}% resident', zorder=2)
        ax.errorbar(v, yy, xerr=[v - lo, hi - v], fmt='none', ecolor='#222222', elinewidth=.6, capsize=1, zorder=3)
    ax.axvline(0, color='#555555', lw=.8)
    ax.set_yticks(y); ax.set_yticklabels([n_ for _, n_ in items])
    ax.get_yticklabels()[len(ladder) - 1].set_fontweight('bold')
    ax.set_xlabel('Faster than the default (%), 95% CI'); ax.grid(alpha=.25, axis='x', lw=.5)
    ax.legend(frameon=False, loc='upper right', fontsize=6.5)
    save(fig, 'fig_ablation')


def fig_draft_value(rows):
    """What the draft adds on top of ENU (no draft): admission alone, and admission + learned eviction (ours)."""
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    for mode, lab in ((ADM, 'admission only'), (OURS, 'ours (admission + learned eviction)')):
        live = sorted([r for r in get(rows, kind='live', tokens=24, mode=mode) if 'ratio_vs_enu' in r], key=lambda r: r['slots'])
        x = [pct(r['slots']) for r in live]
        lo = [r['ratio_vs_enu'] - r['enu_ci_lo'] for r in live]; hi = [r['enu_ci_hi'] - r['ratio_vs_enu'] for r in live]
        ax.errorbar(x, [r['ratio_vs_enu'] for r in live], yerr=[lo, hi], marker=MK[mode], color=C[mode], ms=3.5, lw=1.4 if mode == OURS else 1.0, capsize=1.5, label=f'{lab}, benchmark')
    for tok, mk in ((24, 'o'), (96, 's')):
        ho = sorted(get(rows, kind='heldout', tokens=tok, mode=OURS), key=lambda r: r['slots'])
        if ho:
            ax.errorbar([pct(r['slots']) for r in ho], [r['ratio_vs_enu'] for r in ho], yerr=[[r['ratio_vs_enu'] - r['enu_ci_lo'] for r in ho], [r['enu_ci_hi'] - r['ratio_vs_enu'] for r in ho]],
                        fmt=mk, ms=3.5, color='#444444', mfc='none', capsize=1.5, ls='none', label=f'ours, held-out, {tok} tokens')
    ax.axhline(1.0, color='#555555', lw=.8, ls='--')
    xticks(ax, sorted({r['slots'] for r in get(rows, kind='live', tokens=24, mode=ADM)}))
    ax.set_ylabel('Latency / ENU-only latency')
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.45, -.3), ncol=2, fontsize=5.8, columnspacing=.8, handletextpad=.3)
    save(fig, 'fig_draft_value')


def fig_breakdown(analysis, analysis_ours):
    caps = [61, 246, 983, 2976]
    modes = ['demand@lru', 'demand@enu', OURS, 'oraclexbel@lru']
    names = {'demand@lru': 'Default', 'demand@enu': 'ENU', OURS: 'Ours', 'oraclexbel@lru': 'Oracle'}
    fig, axes = plt.subplots(1, len(caps), figsize=(7.0, 1.9), sharey=False)
    for ax, s in zip(axes, caps):
        summary = json.load(open(analysis / 'timeline' / f'slots{s}' / 'timeline_summary.json'))
        by_mode = {k.split('|')[1]: v for k, v in summary.items()}
        ours = json.load(open(analysis_ours / f'slots{s}' / 'timeline_summary.json'))     # Dec 13 session (ours)
        by_mode[OURS] = {k.split('|')[1]: v for k, v in ours.items()}[OURS]
        stall = np.array([by_mode[m]['stall_ms'] / 1000 for m in modes]); mgmt = np.array([by_mode[m]['management_ms'] / 1000 for m in modes])
        base = np.array([(by_mode[m]['latency_ms'] - by_mode[m]['stall_ms'] - by_mode[m]['management_ms']) / 1000 for m in modes])
        x = np.arange(len(modes))
        ax.bar(x, base, color='#56B4E9', label='GPU compute and other work')
        ax.bar(x, mgmt, bottom=base, color='#CC79A7', label='Host planning and dispatch')
        ax.bar(x, stall, bottom=base + mgmt, color='#D55E00', label='Waiting for expert copies')
        ax.set_xticks(x); ax.set_xticklabels([names[m] for m in modes], fontsize=6.5)
        ax.set_title(f'{pct(s):.0f}% resident', fontsize=7.5); ax.grid(alpha=.25, axis='y', lw=.5)
        if s == caps[0]:
            ax.set_ylabel('Time per request (s)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(.5, -.08))
    fig.tight_layout(w_pad=.8)
    save(fig, 'fig_breakdown')


def fig_replay_live(rows, replay_rows):
    by = {(r['policy'], r['capacity']): r['model_ms_vs_demand'] for r in replay_rows}
    pairs = [('demand@enu', 'demand+enu', 'ENU only', C['demand@enu'], 's'),
             ('new_resid@lru', 'ridge K=8', 'Draft top-8, LRU', C['new_ridge@lru'], '^'),
             (OURS, REPLAY_OURS, 'Ours', C[OURS], 'D')]
    fig, ax = plt.subplots(figsize=(3.3, 2.8))
    lim = [.55, 1.05]
    ax.plot(lim, lim, color='#999999', lw=.8, ls='--')
    for live_mode, rep, label, color, mk in pairs:
        pts = [(by[(rep, r['slots'])], r['ratio'], r['slots']) for r in get(rows, kind='live', tokens=24, mode=live_mode) if (rep, r['slots']) in by]
        ax.scatter([q[0] for q in pts if q[2] <= 1023], [q[1] for q in pts if q[2] <= 1023], marker=mk, color=color, s=18, label=label)
        ax.scatter([q[0] for q in pts if q[2] > 1023], [q[1] for q in pts if q[2] > 1023], marker=mk, facecolors='none', edgecolors=color, s=18)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal'); ax.grid(alpha=.25, lw=.5)
    ax.set_xlabel('Replay: modeled time ratio'); ax.set_ylabel('Live: measured latency ratio')
    ax.legend(frameon=False, loc='upper left')
    save(fig, 'fig_replay_live')


def fig_hitrate(replay_dirs):
    """Expert hit rate vs residency: our replay (validation passes) against numbers published by SeqMoE, SP-MoE and SPICE."""
    rows = []
    for d in replay_dirs:
        rows += json.load(open(Path(d) / 'residency.json'))
    names = {'demand': ('Default LRU (ours, replay)', '#555555', 'o'), 'demand+enu': ('ENU only (ours, replay)', '#0072B2', 's'),
             REPLAY_OURS: ('Ours (replay)', '#D55E00', 'D')}
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    for pol, (lab, col, mk) in names.items():
        pts = sorted({r['capacity']: r['hit_rate'] for r in rows if r['policy'] == pol}.items())
        ax.plot([pct(s) for s, _ in pts], [100 * h for _, h in pts], marker=mk, color=col, ms=3, lw=1.4 if mk == 'D' else 1, label=lab)
    seq_x = [15, 25, 35, 45]
    ax.plot(seq_x, [84.56, 91.72, 95.09, 96.97], marker='*', ms=6, mfc='none', color='#009E73', lw=.8, ls='--', label='SeqMoE (published)')
    ax.plot(seq_x, [60.02, 74.24, 84.49, 88.50], marker='*', ms=6, mfc='none', color='#999999', lw=.8, ls='--', label='LRU in SeqMoE (published)')
    ax.scatter([9.4], [40.06], marker='P', s=28, facecolors='none', edgecolors='#CC79A7', label='SP-MoE (published)')
    ax.scatter([9.4], [21.85], marker='P', s=28, facecolors='none', edgecolors='#999999', label='AdapMoE in SP-MoE (published)')
    ax.scatter([28.6], [97.0], marker='X', s=28, facecolors='none', edgecolors='#E69F00', label='SPICE (published)')
    ax.scatter([28.6], [84.3], marker='X', s=28, facecolors='none', edgecolors='#999999', label='LRU in SPICE (published)')
    ax.set_xlabel('Experts resident on GPU (% of all experts)'); ax.set_ylabel('Expert hit rate (%)')
    ax.set_xlim(0, 50); ax.set_ylim(0, 100); ax.grid(alpha=.25, lw=.5)
    ax.legend(frameon=False, fontsize=5.8, loc='upper center', bbox_to_anchor=(.45, -.28), ncol=2, columnspacing=.8, handletextpad=.3)
    save(fig, 'fig_hitrate')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--analysis', type=Path, required=True)
    p.add_argument('--timeline', type=Path, default=Path('experiments/sweep_analysis_v1'), help='dir with timeline/slots*/timeline_summary.json')
    p.add_argument('--replay', type=Path, default=Path('experiments/sweep_replay_validation_v1'))
    p.add_argument('--timeline-ours', type=Path, default=Path('experiments/sweep_analysis_final_v1/timeline'), help='analyze_timeline output per slots for the Dec 13 sessions')
    p.add_argument('--hitrate-replays', nargs='*', default=['experiments/sweep_replay_validation_v1', 'experiments/hitrate_curve_replay_v1',
                                                            'experiments/draft_evict_v1/validation_lrn_v1dist', 'experiments/draft_evict_v1/validation_lrn_v1dist_extra'])
    p.add_argument('--spice', type=Path, default=None, help='json {slots: replay time ratio vs demand} for SPICE-style')
    a = p.parse_args()
    rows = json.load(open(a.analysis / 'summary.json'))
    replay_rows = json.load(open(a.replay / 'residency.json'))
    for d in ('experiments/draft_evict_v1/validation_lrn_v1dist', 'experiments/draft_evict_v1/validation_lrn_v1dist_extra'):   # ours in replay
        if (Path(d) / 'residency.json').exists():
            replay_rows += [r for r in json.load(open(Path(d) / 'residency.json')) if r['policy'] == REPLAY_OURS]
    sp = spice_projection(rows, replay_rows, json.load(open(a.spice))) if a.spice else None
    fig_main(rows, sp); fig_ablation(rows); fig_draft_value(rows); fig_breakdown(a.timeline, a.timeline_ours); fig_replay_live(rows, replay_rows)
    if all((Path(d) / 'residency.json').exists() for d in a.hitrate_replays):
        fig_hitrate(a.hitrate_replays)
    print('wrote', sorted(x.name for x in OUT.iterdir()))


if __name__ == '__main__':
    main()
