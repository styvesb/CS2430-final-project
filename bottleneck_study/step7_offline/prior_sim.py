"""CPU-only: does a per-expert popularity prior help the ENU eviction rule?
ENU estimates each expert's use rate as (decayed uses + W * prior) / (decayed layer runs + W). The runtime prototype uses
one flat prior (16.3/128). Here the prior is each expert's use frequency on the *test* split (evaluation stays on
validation), with weight W = 2, 8 or 32, cold per request or warm across requests.
usage: prior_sim.py head_rankings_val_test.npz out.json 768,992,1984,2976 <request limit> <processes>"""
import json, multiprocessing, sys, time
import numpy as np
import evict_sim as es

def job(a):
    cap, prior, weight, warm = a; t0 = time.time()
    es.PRIOR = GLOBAL if prior == 'global' else 16.3 / 128; es.WEIGHT = weight
    loads, uses, npass = es.simulate(cap, 'enu', None, 0.9, warm)
    return dict(slots=cap, prior=prior, weight=weight, warm=warm, loads_per_pass=loads / npass, seconds=round(time.time() - t0, 1))

if __name__ == '__main__':
    path, out = sys.argv[1], sys.argv[2]; caps = [int(x) for x in sys.argv[3].split(',')]
    es.load(path, int(sys.argv[4]))
    with np.load(path, allow_pickle=False) as d:
        cal = d['splits'] == 'test'; routing = d['routing'][cal]
    need = np.zeros((len(routing), es.KEYS), dtype=bool)
    idx = (np.arange(es.LAYERS)[None, None, :, None] * es.EXPERTS + routing).reshape(len(routing), -1)
    np.put_along_axis(need, idx.astype(np.int64), True, axis=1)
    GLOBAL = np.clip(need.mean(axis=0), 1e-3, 1.0)
    print('global prior: min %.4f median %.4f max %.4f; top-768/992/1984/2976 experts cover %s of uses' % (
        GLOBAL.min(), np.median(GLOBAL), GLOBAL.max(), [round(float(np.sort(GLOBAL)[::-1][:c].sum() / GLOBAL.sum()), 3) for c in (768, 992, 1984, 2976)]), flush=True)
    variants = [('flat', 2.0, False), ('flat', 2.0, True), ('global', 2.0, False), ('global', 8.0, False), ('global', 32.0, False), ('global', 8.0, True), ('global', 32.0, True)]
    rows = []
    with multiprocessing.get_context('fork').Pool(int(sys.argv[5])) as pool:
        for r in pool.imap_unordered(job, [(c, *v) for c in caps for v in variants]):
            rows.append(r); print(f"{r['slots']:5d} prior {r['prior']:6s} W {r['weight']:4.0f} {'warm' if r['warm'] else 'cold'} loads/pass {r['loads_per_pass']:7.1f} {r['seconds']:6.1f}s", flush=True)
    rows.sort(key=lambda r: (r['slots'], r['warm'], r['prior'], r['weight']))
    json.dump(dict(requests=len(es.D['reqs']), rows=rows), open(out, 'w'), indent=1)
    for r in rows: print(f"{r['slots']:5d} {'warm' if r['warm'] else 'cold'} prior {r['prior']:6s} W {r['weight']:4.0f} loads/pass {r['loads_per_pass']:7.1f}")
