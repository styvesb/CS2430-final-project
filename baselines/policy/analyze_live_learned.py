"""Paired live comparison of the modes of one capacity session (ratio of summed latency, prompt-level bootstrap).

  python -m baselines.policy.analyze_live_learned experiments/live_learned_v1/slots614 [--ref new_resid@resid_cal_enu_la1]
"""
import argparse, json, collections
import numpy as np


def main():
    p = argparse.ArgumentParser(); p.add_argument('dirs', nargs='+'); p.add_argument('--ref', default='new_resid@resid_cal_enu_la1')
    a = p.parse_args(); rng = np.random.default_rng(2430)
    for d in a.dirs:
        rows = [json.loads(l) for l in open(f'{d}/measured.jsonl')]
        by = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in rows:
            by[(r['max_tokens'], r['mode'] if 'mode' in r else None)][r['prompt_id']].append(r['timing']['request_latency_ms'])
        print('==', d)
        for tok in sorted({k[0] for k in by}):
            modes = sorted({k[1] for k in by if k[0] == tok})
            prompts = sorted(set.intersection(*[set(by[(tok, m)]) for m in modes]))
            lat = {m: np.array([np.mean(by[(tok, m)][q]) for q in prompts]) for m in modes}
            base = 'demand@lru'
            print(f'-- {tok} tokens, {len(prompts)} prompts (ratios, 95% CI over prompts)')
            for m in modes:
                for ref in (base, a.ref):
                    if m == ref: continue
                    idx = rng.integers(0, len(prompts), (10000, len(prompts)))
                    r = lat[m][idx].sum(1) / lat[ref][idx].sum(1)
                    print(f'  {m:40s} / {ref:32s} {lat[m].sum() / lat[ref].sum():.3f} [{np.quantile(r, .025):.3f}, {np.quantile(r, .975):.3f}]')
            print('  mean latency s: ' + ', '.join(f'{m}={lat[m].mean() / 1e3:.2f}' for m in modes))
if __name__ == '__main__':
    main()
