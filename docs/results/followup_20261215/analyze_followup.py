"""Paired analysis of capacity sessions (ratio of summed latency over prompts, prompt-level bootstrap, 10,000 resamples,
seed 2430 -- the definition of baselines/policy/analyze_live_learned.py).

  python analyze_followup.py DIR [DIR ...] [--warm-only] [--cold DIR_OF_COLD_SESSION_WITH_SAME_SLOTS ...]

--decode      compare the time after the first token instead of the whole request
--warm-only   use only rows whose cache was kept from the previous request (drops the first request of each sequence)
--cold D      also print, per mode, latency and copies relative to the cold session D (same prompts; cross-session)
"""
import json, sys, collections
import numpy as np

NAMES = {'demand@lru': 'default', 'demand@enu': 'ENU', 'demand': 'ENU', 'new_resid@resid_cal_enu_la1': 'adm+ENU',
         'new_resid@resid_cal_enu_la1+lrn': 'final', 'next_ridge': 'next-head', 'new_ridge@lru': 'top8+LRU', 'new_resid@resid_cal_enu_la1+lrnnd': 'no-draft'}


DECODE = False   # --decode: use latency after the first token (request latency minus time to first token)


def load(d, warm_only=False):
    rows = [json.loads(l) for l in open(f'{d}/measured.jsonl')]
    n_all = len(rows)
    if warm_only:
        rows = [r for r in rows if r['cache_state'] == 'warm']
    lat, cop, tok, ttf = (collections.defaultdict(lambda: collections.defaultdict(list)) for _ in range(4))
    spec = collections.defaultdict(lambda: collections.Counter())
    modes = []
    for r in rows:
        m, q = NAMES[r['mode']], r['prompt_id']
        if m not in modes: modes.append(m)
        ex = r['diagnostics']['measurement']['execution']
        lat[m][q].append(r['timing']['request_latency_ms'] - (r['timing']['ttft_ms'] if DECODE else 0)); ttf[m][q].append(r['timing']['ttft_ms']); cop[m][q].append(ex['cache_loads']); tok[q][m].append(tuple(r['token_ids']))
        c = ex['load_lifecycle']['counts']
        spec[m]['prefetch'] += c.get('speculative_loads', 0); spec[m]['unused'] += c.get('speculative_never_used_so_far', 0); spec[m]['n'] += 1
    order = [m for m in ('default', 'ENU', 'adm+ENU', 'final', 'next-head', 'top8+LRU', 'no-draft') if m in modes]
    prompts = sorted(tok)
    assert all(q in lat[m] for m in order for q in prompts), 'a mode is missing a prompt'
    L = {m: np.array([np.mean(lat[m][q]) for q in prompts]) for m in order}
    C = {m: np.array([np.mean(cop[m][q]) for q in prompts]) for m in order}
    T = {m: np.array([np.mean(ttf[m][q]) for q in prompts]) for m in order}
    mismatch = sum(1 for q in prompts if len({t for m in order for t in tok[q][m]}) != 1)
    return dict(T=T, dir=d, n_all=n_all, n=len(rows), prompts=prompts, modes=order, L=L, C=C, mismatch=mismatch, spec=spec,
                tokens=sorted({r['max_tokens'] for r in rows}), slots=rows[0]['slots'])


def ratio(a, b, rng=None):
    # As benchmarks/sweep_analysis_final.py: one resample matrix from a generator seeded 2430, shared by every comparison
    # with the same number of prompts (so comparisons within a session use the same resampled prompts).
    idx = np.random.default_rng(2430).integers(0, len(a), size=(10000, len(a)))
    bs = a[idx].sum(1) / b[idx].sum(1)
    return a.sum() / b.sum(), np.quantile(bs, .025), np.quantile(bs, .975)


def main():
    args = sys.argv[1:]
    global DECODE
    warm_only = '--warm-only' in args
    DECODE = '--decode' in args
    if DECODE: print('(latency = time after the first token)')
    cold = []
    if '--cold' in args:
        i = args.index('--cold'); cold = args[i + 1:]; args = args[:i]
    dirs = [a for a in args if a not in ('--warm-only', '--decode')]
    coldby = {}
    for d in cold:
        s = load(d); coldby[s['slots']] = s
    for d in dirs:
        s = load(d, warm_only); rng = np.random.default_rng(2430); P = len(s['prompts'])
        print(f"== {d}: slots {s['slots']}, {s['tokens']} tokens, {s['n']} of {s['n_all']} rows used, {P} prompts, "
              f"prompts with a token mismatch across modes/repetitions: {s['mismatch']}")
        for m in s['modes']:
            sp = s['spec'][m]
            print(f"  {m:10s} mean latency {s['L'][m].mean() / 1e3:6.2f} s (first token {s['T'][m].mean() / 1e3:5.2f} s)  copies/request {s['C'][m].mean():9.1f}"
                  f"  prefetch copies/request {sp['prefetch'] / sp['n']:7.1f} (never used {sp['unused'] / sp['n']:5.1f})")
        refs = [r for r in ('default', 'ENU', 'adm+ENU', 'final') if r in s['modes']]
        for ref in refs:
            for m in s['modes']:
                if s['modes'].index(m) <= s['modes'].index(ref): continue
                pt, lo, hi = ratio(s['L'][m], s['L'][ref], rng)
                wins = int((s['L'][m] < s['L'][ref]).sum())
                print(f"  {m:10s}/ {ref:8s} latency {pt:.3f} [{lo:.3f}, {hi:.3f}]  faster on {wins}/{P}  copies {s['C'][m].sum() / s['C'][ref].sum():.3f}")
        c = coldby.get(s['slots'])
        if c is not None:
            common = [q for q in s['prompts'] if q in c['prompts']]
            si = [s['prompts'].index(q) for q in common]; ci = [c['prompts'].index(q) for q in common]
            for m in s['modes']:
                if m not in c['modes']: continue
                pt, lo, hi = ratio(s['L'][m][si], c['L'][m][ci], rng)
                print(f"  {m:10s} this / cold session ({len(common)} prompts): latency {pt:.3f} [{lo:.3f}, {hi:.3f}]  copies {s['C'][m][si].sum() / c['C'][m][ci].sum():.3f}")


if __name__ == '__main__':
    main()
