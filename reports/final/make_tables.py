"""CPU only: LaTeX tables for the final report, generated from the analysis outputs (no hand-typed numbers).

  .venv/bin/python reports/final/make_tables.py --analysis experiments/sweep_analysis_v2
"""
import argparse
import json
from pathlib import Path

OUT = Path('reports/final/tables')
TOTAL = 6144
ADM = 'new_resid@resid_cal_enu_la1'            # calibrated admission + ENU eviction (no learned eviction)
OURS = ADM + '+lrn'                              # ours: calibrated admission + learned draft-informed eviction
MODES = [('demand@enu', 'ENU only'), ('new_ridge@lru', 'Draft top-8'), (ADM, 'Adm.\\,+\\,ENU'), (OURS, 'Ours'), ('oraclexbel@lru', 'Oracle+Belady')]
HEAD = ' & '.join(f'\\textbf{{{n}}}' if m == OURS else n for m, n in MODES)


def get(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def cell(r, bold=False):
    s = f"{r['ratio']:.3f}\\,[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]"
    return f'\\textbf{{{s}}}' if bold else s


def main_table(rows):
    live = get(rows, kind='live', tokens=24)
    slots = sorted({r['slots'] for r in live})
    extra = OUT / 'followup_top8.json'   # draft top-8 at the sizes the main sweep skipped (make_followup_tables.py)
    extra = json.load(open(extra)) if extra.exists() else {}
    lines = ['\\begin{tabular}{rrrccccc}', '\\toprule',
             'Cache & Slots & Default (s) & ' + HEAD + ' \\\\', '\\midrule']
    for s in slots:
        d = get(live, slots=s, mode='demand@lru')[0]
        cells = []
        for m, _ in MODES:
            r = get(live, slots=s, mode=m)
            if not r and extra.get(str(s), {}).get('mode') == m:
                r = [extra[str(s)]]
            cells.append(cell(r[0], bold=(m == OURS)) if r else '--')
        lines.append(f"{100 * s / TOTAL:.1f}\\% & {s} & {d['mean_latency_ms'] / 1000:.2f} & " + ' & '.join(cells) + ' \\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    (OUT / 'tab_main.tex').write_text('\n'.join(lines) + '\n')


def heldout_table(rows):
    ho = [r for r in rows if r['kind'] == 'heldout']
    keys = sorted({(r['slots'], r['tokens']) for r in ho}, key=lambda k: (k[1], k[0]))
    lines = ['\\begin{tabular}{rrrccccc}', '\\toprule', 'Cache & Tokens & $n$ & ' + HEAD + ' \\\\', '\\midrule']
    for s, t in keys:
        sub = get(ho, slots=s, tokens=t)
        n = get(sub, mode=OURS)[0]['n_requests']
        cells = [cell(get(sub, mode=m)[0], bold=(m == OURS)) for m, _ in MODES]
        lines.append(f"{100 * s / TOTAL:.0f}\\% & {t} & {n} & " + ' & '.join(cells) + ' \\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    (OUT / 'tab_heldout.tex').write_text('\n'.join(lines) + '\n')


def draft_value_table(rows):
    """Latency relative to ENU only (no draft): admission alone, and ours (admission + learned eviction)."""
    sets = [('live', 24)] + [('heldout', 24), ('heldout', 96)]
    lines = ['\\begin{tabular}{lrrcc}', '\\toprule', 'Set & Cache & Tokens & Adm.\\,+\\,ENU / ENU & \\textbf{Ours} / ENU \\\\', '\\midrule']
    f = lambda r: f"{r['ratio_vs_enu']:.3f} [{r['enu_ci_lo']:.3f}, {r['enu_ci_hi']:.3f}]" + ('' if r['enu_paired'] else '$^*$')
    for kind, t in sets:
        for r in sorted(get(rows, kind=kind, tokens=t, mode=OURS), key=lambda r: r['slots']):
            adm = get(rows, kind=kind, tokens=t, mode=ADM, slots=r['slots'])[0]
            lines.append(f"{'benchmark' if kind == 'live' else 'held-out'} & {100 * r['slots'] / TOTAL:.0f}\\% & {t} & {f(adm)} & {f(r)} \\\\")
    lines += ['\\bottomrule', '\\end{tabular}']
    (OUT / 'tab_draft_value.tex').write_text('\n'.join(lines) + '\n')


def replay_ratios():
    """{(approach, slots): modeled-time ratio vs demand+LRU at the same slot count} from the replay outputs that exist."""
    out = {}
    def load(path):
        p = Path(path) / 'residency.json'
        return json.load(open(p)) if p.exists() else []
    base = load('experiments/sweep_replay_validation_v1')
    names = {'ridge K=8': 'Draft top-8 + LRU', 'demand+enu': 'ENU only', 'adaptive(m=0.0,v=0.1,la=1) +enu': 'Admission + ENU', 'ours+lrnh(4)': 'Ours'}
    for r in base + load('experiments/draft_evict_v1/validation_lrn_v1dist') + load('experiments/draft_evict_v1/validation_lrn_v1dist_extra'):
        if r['policy'] in names:
            out[(names[r['policy']], r['capacity'])] = r['model_ms_vs_demand']
    other = load('experiments/baselines_sweep_caps_v1')
    dem = {r['capacity']: r['model_ms'] for r in other if r['policy'] == 'demand'}
    for r in other:
        if r['policy'] in ('previous_pass', 'moeinf') and r['capacity'] in dem:
            out[({'previous_pass': 'Previous pass + LRU', 'moeinf': 'MoE-Infinity-style + LRU'}[r['policy']], r['capacity'])] = r['model_ms'] / dem[r['capacity']]
    for tag, label in (('trained', 'SPICE-style'), ('frozen', 'Gate-lookahead')):
        sp = load(f'experiments/spice_rebuild_v2/replay_{tag}_validation_v2')
        dem = {r['budget_capacity']: r['model_ms'] for r in sp if r['policy'] == 'demand'}
        lab = {'spice-eqmem': ' (equal memory)', 'spice': ' (same slots)', 'spice-eqmem+enu': ' + ENU (equal memory)', 'spice+enu': ' + ENU (same slots)'}
        for r in sp:
            if r['policy'] in lab and r['budget_capacity'] in dem:
                out[(label + lab[r['policy']], r['budget_capacity'])] = r['model_ms'] / dem[r['budget_capacity']]
    return out


def replay_table():
    ratios = replay_ratios()
    caps = [61, 123, 246, 492, 983, 1984, 2976]
    order = ['Draft top-8 + LRU', 'Previous pass + LRU', 'MoE-Infinity-style + LRU', 'Gate-lookahead (equal memory)',
             'SPICE-style (equal memory)', 'SPICE-style + ENU (equal memory)', 'ENU only', 'Admission + ENU', 'Ours']
    deploy = [o for o in order if any((o, c) in ratios for c in caps)]
    lines = ['\\begin{tabular}{l' + 'c' * len(caps) + '}', '\\toprule', 'Approach & ' + ' & '.join(f'{100 * c / TOTAL:.0f}\\%' for c in caps) + ' \\\\', '\\midrule']
    for o in deploy:
        cells = []
        for c in caps:
            v = ratios.get((o, c))
            best = min((ratios[(x, c)] for x in deploy if (x, c) in ratios), default=None)
            cells.append('--' if v is None else (f'\\textbf{{{v:.3f}}}' if abs(v - best) < 1e-9 else f'{v:.3f}'))
        lines.append((f'\\textbf{{{o}}}' if o == 'Ours' else o.replace('&', '\\&')) + ' & ' + ' & '.join(cells) + ' \\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    (OUT / 'tab_replay.tex').write_text('\n'.join(lines) + '\n')
    json.dump({f'{k[0]}|{k[1]}': v for k, v in ratios.items()}, open(OUT / 'replay_ratios.json', 'w'), indent=1)


def hit_table():
    rows = []
    for d in ('experiments/sweep_replay_validation_v1', 'experiments/hitrate_curve_replay_v1',
              'experiments/draft_evict_v1/validation_lrn_v1dist', 'experiments/draft_evict_v1/validation_lrn_v1dist_extra'):
        p = Path(d) / 'residency.json'
        if p.exists():
            rows += json.load(open(p))
    hr = {}
    for r in rows:
        hr[(r['policy'], r['capacity'])] = 100 * r['hit_rate']
    ours = 'ours+lrnh(4)'
    def pair(cap):
        a, b = hr.get(('demand', cap)), hr.get((ours, cap))
        return ('--', '--') if a is None or b is None else (f'{a:.1f}', f'{b:.1f}')
    spec = [('SP-MoE, 9.4\\%', 'AdapMoE 21.9', 'SP-MoE 40.1', 492, '8'), ('SeqMoE, 15\\%', 'LRU 60.0', 'SeqMoE 84.6', 922, '15'),
            ('SeqMoE, 25\\%', 'LRU 74.2', 'SeqMoE 91.7', 1536, '25'), ('SeqMoE, 35\\%', 'LRU 84.5', 'SeqMoE 95.1', 2150, '35'),
            ('SeqMoE, 45\\%', 'LRU 88.5', 'SeqMoE 97.0', 2765, '45'), ('SPICE, 29\\%', 'LRU 84.3', 'SPICE 97.0', 1984, '32')]
    lines = ['\\begin{tabular}{lcccc}', '\\toprule', 'Published (resident) & Their baseline & Their method & Our LRU (at) & Our policy \\\\', '\\midrule']
    for name, b, m, cap, at in spec:
        a, o = pair(cap)
        lines.append(f'{name} & {b} & {m} & {a} ({at}\\%) & {o} \\\\')
    lines += ['\\bottomrule', '\\end{tabular}']
    (OUT / 'tab_published.tex').write_text('\n'.join(lines) + '\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--analysis', type=Path, required=True)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = json.load(open(a.analysis / 'summary.json'))
    main_table(rows); heldout_table(rows); draft_value_table(rows); replay_table(); hit_table()
    print('wrote', sorted(x.name for x in OUT.iterdir()))


if __name__ == '__main__':
    main()
