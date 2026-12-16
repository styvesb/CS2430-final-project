"""CPU only: LaTeX tables for the follow-up checks of the final report (appendix "Follow-Up Checks"), generated from the
raw session outputs (no hand-typed numbers). Ratios and intervals use docs/results/followup_20261215/analyze_followup.py,
which follows benchmarks/sweep_analysis_final.py (ratio of summed per-prompt mean latency, prompt bootstrap, 10,000
resamples, seed 2430).

  python3 reports/final/make_followup_tables.py [--live experiments] [--replay experiments]

--live    directory holding paired_final_v1/ and followup_v1/ (docs/results/final_report_followup_runs.md)
--replay  directory holding replay_fine_v1/ and spice_rebuild_v2/replay_trained_{validation_fine_v1,test_v1}/
          (the replays at 6-14% and on the test split; the replay table is skipped if they are missing)

Also writes tables/followup_top8.json, which make_tables.py uses to fill the draft top-8 column of the main table at the
sizes the main sweep did not run.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'docs/results/followup_20261215'))
import analyze_followup as A  # noqa: E402

OUT = Path(__file__).resolve().parent / 'tables'
TOTAL = 6144
SIZES = [246, 614, 983]


def pct(slots):
    return f'{100 * slots / TOTAL:.0f}\\%'


def cell(s, num, den, bold=False):
    if num not in s['L'] or den not in s['L']:
        return '--'
    r, lo, hi = A.ratio(s['L'][num], s['L'][den])
    t = f'{r:.3f}\\,[{lo:.3f}, {hi:.3f}]'
    return f'\\textbf{{{t}}}' if bold else t


def write(name, lines):
    (OUT / name).write_text('\n'.join(lines) + '\n')


def check(s):
    assert s['mismatch'] == 0, f"token mismatch in {s['dir']}"
    return s


def paired_table(live):
    """Benchmark prompts, cold cache, 24 tokens: the four policies interleaved in one session per size."""
    lines = ['\\begin{tabular}{rccccc}', '\\toprule',
             'Cache & ENU only & Adm.\\,+\\,ENU & \\textbf{Ours} & \\textbf{Ours} / ENU only & \\textbf{Ours} / Adm.\\,+\\,ENU \\\\', '\\midrule']
    for sl in SIZES:
        s = check(A.load(f'{live}/paired_final_v1/slots{sl}'))
        lines.append(f"{pct(sl)} & {cell(s, 'ENU', 'default')} & {cell(s, 'adm+ENU', 'default')} & {cell(s, 'final', 'default', True)} & "
                     f"{cell(s, 'final', 'ENU')} & {cell(s, 'final', 'adm+ENU')} \\\\")
    write('tab_followup_paired.tex', lines + ['\\bottomrule', '\\end{tabular}'])


def warm_table(live):
    """Held-out prompts, cache kept from the previous request (first request of the sequence dropped), 24 tokens."""
    lines = ['\\begin{tabular}{rcccc}', '\\toprule',
             'Cache & \\textbf{Ours} / default & \\textbf{Ours} / ENU only & \\textbf{Ours} / Adm.\\,+\\,ENU & No draft / Adm.\\,+\\,ENU \\\\', '\\midrule']
    for sl in SIZES:
        s = check(A.load(f'{live}/followup_v1/warm_heldout_nodraft/slots{sl}', warm_only=True))
        lines.append(f"{pct(sl)} & {cell(s, 'final', 'default', True)} & {cell(s, 'final', 'ENU')} & {cell(s, 'final', 'adm+ENU')} & "
                     f"{cell(s, 'no-draft', 'adm+ENU')} \\\\")
    write('tab_followup_warm.tex', lines + ['\\bottomrule', '\\end{tabular}'])


def heldout_table(live):
    """All 71 test-split prompts at 24 tokens (six policies per session) and 30 of them at 96 tokens; ratios to the default."""
    lines = ['\\begin{tabular}{rrrccccc}', '\\toprule',
             'Cache & Tokens & Prompts & ENU only & Draft top-8 & Adm.\\,+\\,ENU & \\textbf{Ours} & No draft \\\\', '\\midrule']
    for group, tokens in (('heldout71', 24), ('tok96', 96)):
        for sl in SIZES:
            s = check(A.load(f'{live}/followup_v1/{group}/slots{sl}'))
            assert s['tokens'] == [tokens]
            cells = [cell(s, m, 'default', m == 'final') for m in ('ENU', 'top8+LRU', 'adm+ENU', 'final', 'no-draft')]
            lines.append(f"{pct(sl)} & {tokens} & {len(s['prompts'])} & " + ' & '.join(cells) + ' \\\\')
    write('tab_followup_heldout.tex', lines + ['\\bottomrule', '\\end{tabular}'])


def perlayer_table(live):
    """Per-layer LRU (48 pools) against the single pool with the same number of slots, on the same prompts (two sessions)."""
    lines = ['\\begin{tabular}{rrrcccccc}', '\\toprule',
             ' & & & First token (s) & \\multicolumn{2}{c}{Whole request, per-layer LRU /} & \\multicolumn{3}{c}{After the first token, per-layer LRU /} \\\\',
             '\\cmidrule(lr){5-6}\\cmidrule(lr){7-9}',
             'Tokens & Prompts & Slots & per-layer / shared & default & \\textbf{ours} & default & ENU only & \\textbf{ours} \\\\', '\\midrule']
    f = lambda t: f'{t[0]:.3f}\\,[{t[1]:.3f}, {t[2]:.3f}]'
    for pg, fg in (('perlayer', 'flat_equal'), ('perlayer_tok96', 'flat_equal_tok96')):
        for sl in (624, 960):
            cells = []
            for dec, modes in ((False, ('default', 'final')), (True, ('default', 'ENU', 'final'))):
                A.DECODE = dec
                pl, fl = check(A.load(f'{live}/followup_v1/{pg}/slots{sl}')), check(A.load(f'{live}/followup_v1/{fg}/slots{sl}'))
                assert pl['prompts'] == fl['prompts'] and pl['slots'] == fl['slots'] == sl
                cells += [f(A.ratio(pl['L']['default'], fl['L'][m])) for m in modes]
            A.DECODE = False
            lines.append(f"{pl['tokens'][0]} & {len(pl['prompts'])} & {sl} & {pl['T']['default'].mean() / 1e3:.2f} / {fl['T']['default'].mean() / 1e3:.2f} & "
                         + ' & '.join(cells) + ' \\\\')
    write('tab_followup_perlayer.tex', lines + ['\\bottomrule', '\\end{tabular}'])


def top8_cells(live):
    """Draft top-8 + LRU at the sizes missing from the main sweep (benchmark prompts x 3, 24 tokens, own default)."""
    out = {}
    for sl in (369, 614, 737, 860):
        s = check(A.load(f'{live}/followup_v1/top8/slots{sl}'))
        r, lo, hi = A.ratio(s['L']['top8+LRU'], s['L']['default'])
        out[str(sl)] = {'mode': 'new_ridge@lru', 'ratio': r, 'ci_lo': lo, 'ci_hi': hi, 'default_mean_latency_ms': float(s['L']['default'].mean())}
    json.dump(out, open(OUT / 'followup_top8.json', 'w'), indent=1)


def replay_table(rep):
    """Replays at 6-14% (validation) and on the test split; same ratios as make_tables.replay_ratios."""
    def load(p):
        return json.load(open(Path(rep) / p / 'residency.json'))
    names = {'ridge K=8': 'Draft top-8 + LRU', 'demand+enu': 'ENU only', 'adaptive(m=0.0,v=0.1,la=1) +enu': 'Admission + ENU', 'ours+lrnh(4)': 'Ours'}
    lab = {'spice-eqmem': 'SPICE-style (equal memory)', 'spice-eqmem+enu': 'SPICE-style + ENU (equal memory)', 'spice+enu': 'SPICE-style + ENU (memory not charged)'}
    order = ['Draft top-8 + LRU', 'Previous pass + LRU', 'MoE-Infinity-style + LRU', 'SPICE-style (equal memory)', 'SPICE-style + ENU (equal memory)',
             'SPICE-style + ENU (memory not charged)', 'ENU only', 'Admission + ENU', 'Ours']
    cols = []
    for split, spice, caps in (('validation', 'spice_rebuild_v2/replay_trained_validation_fine_v1', [369, 614, 737, 860]),
                               ('test', 'spice_rebuild_v2/replay_trained_test_v1', [246, 614, 983])):
        out = {}
        for r in load(f'replay_fine_v1/policy_final_{split}') + load(f'replay_fine_v1/ours_lrn_{split}'):
            if r['policy'] in names:
                out[(names[r['policy']], r['capacity'])] = r['model_ms_vs_demand']
        other = load(f'replay_fine_v1/baselines_{split}')
        dem = {r['capacity']: r['model_ms'] for r in other if r['policy'] == 'demand'}
        for r in other:
            if r['policy'] in ('previous_pass', 'moeinf'):
                out[({'previous_pass': 'Previous pass + LRU', 'moeinf': 'MoE-Infinity-style + LRU'}[r['policy']], r['capacity'])] = r['model_ms'] / dem[r['capacity']]
        sp = load(spice)
        dem = {r['budget_capacity']: r['model_ms'] for r in sp if r['policy'] == 'demand'}
        for r in sp:
            if r['policy'] in lab:
                out[(lab[r['policy']], r['budget_capacity'])] = r['model_ms'] / dem[r['budget_capacity']]
        cols += [(split, c, {o: out[(o, c)] for o in order}) for c in caps]
    lines = ['\\begin{tabular}{l' + 'c' * len(cols) + '}', '\\toprule',
             ' & \\multicolumn{4}{c}{Validation split} & \\multicolumn{3}{c}{Test split} \\\\', '\\cmidrule(lr){2-5}\\cmidrule(lr){6-8}',
             'Approach & ' + ' & '.join(pct(c) for _, c, _ in cols) + ' \\\\', '\\midrule']
    for o in order:
        cells = [f'\\textbf{{{v[o]:.3f}}}' if v[o] == min(v.values()) else f'{v[o]:.3f}' for _, _, v in cols]
        lines.append((f'\\textbf{{{o}}}' if o == 'Ours' else o) + ' & ' + ' & '.join(cells) + ' \\\\')
    write('tab_followup_replay.tex', lines + ['\\bottomrule', '\\end{tabular}'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--live', default='experiments')
    p.add_argument('--replay', default='experiments')
    a = p.parse_args()
    paired_table(a.live); warm_table(a.live); heldout_table(a.live); perlayer_table(a.live); top8_cells(a.live)
    if (Path(a.replay) / 'replay_fine_v1').exists():
        replay_table(a.replay)
    else:
        print('replay outputs not found under', a.replay, '- tab_followup_replay.tex not rewritten')
    print('wrote', sorted(x.name for x in OUT.iterdir() if 'followup' in x.name))


if __name__ == '__main__':
    main()
