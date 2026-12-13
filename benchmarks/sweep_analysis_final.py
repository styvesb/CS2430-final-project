"""CPU only: analysis for the final report, merging the Dec 13 sessions (full policy, '+lrn') with the Dec 11-12 sessions.

Sessions are listed by priority: for every (kind, slots, tokens, mode) the row comes from the first session that ran that
mode, so the newest data is used where it exists and every other policy is reused from the earlier sessions.
Every row's `ratio` is the paired ratio to the default (demand@lru) *of its own session*, with a 95% bootstrap CI over
prompts (10,000 resamples, seed 2430; repetitions averaged inside a prompt), as in benchmarks/sweep_analysis.py.

Cross-references (`ratio_vs_enu`, `ratio_vs_adm`; ENU only and admission+ENU without learned eviction):
  same session  paired ratio, as above (also when another session ran both policies, e.g. an earlier held-out session);
  other session ratio of the two policies' ratios to their own session's default, with one joint prompt resample
                applied to both sessions (the prompts are identical); `*_paired` says which one was used.
Writes <out>/summary.json and <out>/summary.csv; never overwrites an existing output directory.

  .venv/bin/python benchmarks/sweep_analysis_final.py --out experiments/sweep_analysis_final_v1
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE, ENU, ADM = 'demand@lru', 'demand@enu', 'new_resid@resid_cal_enu_la1'
OURS = ADM + '+lrn'
SESSIONS = [('live', Path('experiments/live_final_v1')), ('live', Path('experiments/sweep_live_v1')), ('live', Path('experiments/sweep_fine_v1')),
            ('heldout', Path('experiments/live_learned_v3')), ('heldout', Path('experiments/sweep_heldout_v1'))]
N_BOOT = 10000


def load(d):
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))       # tokens -> mode -> prompt -> [latency]
    toks = defaultdict(dict)
    pure = defaultdict(lambda: [0, 0])
    for line in open(d / 'measured.jsonl'):
        r = json.loads(line); t = r['max_tokens']
        by[t][r['mode']][r['prompt_id']].append(r['timing']['request_latency_ms'])
        toks[(t, r['mode'])][(r['prompt_id'], r['repeat'])] = r['token_ids']
        if 'belady_ok' in r:
            pure[(t, r['mode'])][0] += bool(r['belady_ok']); pure[(t, r['mode'])][1] += 1
    return json.load(open(d / 'config.json')), by, toks, pure


def means(per):
    return {p: float(np.mean(v)) for p, v in per.items()}


def ratio_ci(num, den, idx, prompts):
    """sum(num)/sum(den) over prompts; num/den: list of (mode-means, base-means) pairs multiplied as ratios of ratios."""
    def value(sel):
        out = 1.0
        for (m, b), sign in zip(num + den, [1] * len(num) + [-1] * len(den)):
            out *= (m[sel].sum(1) / b[sel].sum(1)) ** sign if sel.ndim == 2 else (m[sel].sum() / b[sel].sum()) ** sign
        return out
    point = float(value(np.arange(len(prompts))))
    boots = value(idx)
    return point, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    data = {}                                    # (kind, slots, tokens, mode) -> (session, per-prompt means, base per-prompt means)
    alls = defaultdict(dict)                     # (kind, slots, tokens, mode) -> {session: per-prompt means} for every session
    meta = {}
    for kind, root in SESSIONS:
        for d in sorted((x for x in root.glob('slots*') if x.is_dir() and (x / 'complete.json').exists()), key=lambda x: int(x.name[5:])):
            cfg, by, toks, pure = load(d)
            for t in by:
                base = means(by[t][BASE])
                for mode, per in by[t].items():
                    key = (kind, cfg['slots'], t, mode)
                    alls[key][str(d)] = means(per)
                    if key in data:
                        continue
                    ref, cur = toks[(t, BASE)], toks[(t, mode)]
                    ok, cnt = pure.get((t, mode), (None, None))
                    data[key] = (str(d), means(per), base)
                    meta[key] = dict(pages=cfg['pages'], n_requests=sum(len(v) for v in per.values()),
                                     mean_latency_ms=float(np.mean([x for v in per.values() for x in v])),
                                     same_tokens=sum(cur[k] == ref[k] for k in cur if k in ref), compared=sum(k in ref for k in cur),
                                     belady_pure=None if cnt is None else f'{ok}/{cnt}')
    rows = []
    for key in sorted(data, key=lambda k: (k[0], k[1], k[2], k[3])):
        kind, slots, t, mode = key
        sess, m, b = data[key]
        prompts = sorted(set(m) & set(b))
        rng = np.random.default_rng(2430)
        idx = rng.integers(0, len(prompts), size=(N_BOOT, len(prompts)))
        arr = lambda d_: np.array([d_[p] for p in prompts])
        own = (arr(m), arr(b))
        point, lo, hi = ratio_ci([own], [], idx, prompts)
        row = dict(kind=kind, slots=slots, tokens=t, mode=mode, session=sess, n_prompts=len(prompts), **meta[key], ratio=point, ci_lo=lo, ci_hi=hi)
        for tag, ref_mode in (('enu', ENU), ('adm', ADM)):
            rk = (kind, slots, t, ref_mode)
            if rk not in data or ref_mode == mode:
                continue
            rs, rm, rb = data[rk]
            common = [x for x in alls[key] if x in alls[rk]]
            if rs == sess:
                v = ratio_ci([(arr(m), arr(rm))], [], idx, prompts)
            elif common:                                     # paired in a session that ran both
                v = ratio_ci([(arr(alls[key][common[0]]), arr(alls[rk][common[0]]))], [], idx, prompts); rs = sess
            else:
                v = ratio_ci([own], [(arr(rm), arr(rb))], idx, prompts)
            row.update({f'ratio_vs_{tag}': v[0], f'{tag}_ci_lo': v[1], f'{tag}_ci_hi': v[2], f'{tag}_paired': rs == sess})
        rows.append(row)
    (a.out / 'summary.json').write_text(json.dumps(rows, indent=1))
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(a.out / 'summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    bad = [r for r in rows if r['same_tokens'] != r['compared']]
    print(f'{len(rows)} rows; token mismatches vs default: {len(bad)}')
    for r in bad:
        print('  MISMATCH', r['kind'], r['slots'], r['tokens'], r['mode'], f"{r['same_tokens']}/{r['compared']}")
    for r in rows:
        if r['belady_pure'] is not None and r['belady_pure'].split('/')[0] != r['belady_pure'].split('/')[1]:
            print('  IMPURE BELADY', r['kind'], r['slots'], r['mode'], r['belady_pure'])


if __name__ == '__main__':
    main()
