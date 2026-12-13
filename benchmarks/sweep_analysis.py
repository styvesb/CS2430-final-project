"""CPU only: paired analysis of the Dec 11 live sweep (experiments/sweep_live_v1, sweep_heldout_v1).

For every session and mode: mean latency, ratio to the default (demand@lru) with a 95% bootstrap CI over prompts (paired:
each resample draws prompts, and the ratio is sum(mode latency)/sum(default latency) over the drawn prompts, repetitions
averaged inside a prompt), the output-token identity check against the default, and Belady purity.
Writes <out>/summary.json and <out>/summary.csv. Never overwrites an existing output directory.

  .venv/bin/python benchmarks/sweep_analysis.py --out experiments/sweep_analysis_v1
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE = 'demand@lru'
SESSIONS = [('live', Path('experiments/sweep_live_v1')), ('live', Path('experiments/sweep_fine_v1')),
            ('heldout', Path('experiments/sweep_heldout_v1'))]


def load(session_dir):
    rows = [json.loads(line) for line in open(session_dir / 'measured.jsonl')]
    cfg = json.load(open(session_dir / 'config.json'))
    return cfg, rows


def bootstrap_ratio(mode_by_prompt, base_by_prompt, rng, n=10000):
    prompts = sorted(set(mode_by_prompt) & set(base_by_prompt))
    m = np.array([mode_by_prompt[p] for p in prompts]); b = np.array([base_by_prompt[p] for p in prompts])
    point = m.sum() / b.sum()
    idx = rng.integers(0, len(prompts), size=(n, len(prompts)))
    boots = m[idx].sum(1) / b[idx].sum(1)
    return point, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), len(prompts)


def analyse(kind, path):
    cfg, rows = load(path)
    rng = np.random.default_rng(2430)
    out = []
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))        # (tokens) -> mode -> prompt -> [latency]
    tokens = defaultdict(dict)                                              # (tokens, mode) -> (prompt, repeat) -> ids
    pure = defaultdict(lambda: [0, 0])
    for r in rows:
        t = r['max_tokens']
        by[t][r['mode']][r['prompt_id']].append(r['timing']['request_latency_ms'])
        tokens[(t, r['mode'])][(r['prompt_id'], r['repeat'])] = r['token_ids']
        if 'belady_ok' in r:
            pure[(t, r['mode'])][0] += bool(r['belady_ok']); pure[(t, r['mode'])][1] += 1
    for t in sorted(by):
        base = {p: float(np.mean(v)) for p, v in by[t][BASE].items()}
        for mode, per in by[t].items():
            mean_by_prompt = {p: float(np.mean(v)) for p, v in per.items()}
            point, lo, hi, n = bootstrap_ratio(mean_by_prompt, base, rng)
            ref = tokens[(t, BASE)]; cur = tokens[(t, mode)]
            same = sum(cur[k] == ref[k] for k in cur if k in ref); total = sum(k in ref for k in cur)
            ok, cnt = pure.get((t, mode), (None, None))
            enu = {q: float(np.mean(v)) for q, v in by[t]['demand@enu'].items()}
            e_point, e_lo, e_hi, _ = bootstrap_ratio(mean_by_prompt, enu, rng)
            out.append(dict(kind=kind, ratio_vs_enu=e_point, enu_ci_lo=e_lo, enu_ci_hi=e_hi, slots=cfg['slots'], pages=cfg['pages'], tokens=t, mode=mode, n_prompts=n,
                            n_requests=sum(len(v) for v in per.values()),
                            mean_latency_ms=float(np.mean([x for v in per.values() for x in v])),
                            ratio=point, ci_lo=lo, ci_hi=hi, same_tokens=same, compared=total,
                            belady_pure=None if cnt is None else f'{ok}/{cnt}'))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    results = []
    for kind, root in SESSIONS:
        for d in sorted((x for x in root.glob('slots*') if x.is_dir()), key=lambda x: int(x.name[5:])):  # missing root: no sessions
            if d.is_dir() and (d / 'complete.json').exists():
                results += analyse(kind, d)
    (a.out / 'summary.json').write_text(json.dumps(results, indent=1))
    with open(a.out / 'summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(results[0])); w.writeheader(); w.writerows(results)
    bad = [r for r in results if r['same_tokens'] != r['compared']]
    print(f'{len(results)} rows; sessions with token mismatches vs default: {len(bad)}')
    for r in bad:
        print('  MISMATCH', r['kind'], r['slots'], r['tokens'], r['mode'], f"{r['same_tokens']}/{r['compared']}")
    for r in results:
        if r['belady_pure'] is not None and r['belady_pure'].split('/')[0] != r['belady_pure'].split('/')[1]:
            print('  IMPURE BELADY', r['kind'], r['slots'], r['mode'], r['belady_pure'])


if __name__ == '__main__':
    main()
