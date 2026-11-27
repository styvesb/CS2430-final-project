"""CPU-only comparison of eviction rules for the shared expert pool (demand loading, no prefetch).

Every rule answers one question on a miss with a full pool: which resident expert to drop.
  lru        least recently used (the runtime's default)
  lfu        fewest uses so far (rate estimate only)
  enu        largest expected time until next use = layers until the expert's layer runs again
             + 48 layers for every further pass it is expected to sit unused, from its use rate
  enu+<head> same, but for layers still to run in this pass the chance of use comes from the head's
             ranking for this pass (rank -> probability calibrated on the *test* split; evaluation
             is on the validation split); enu+oracle uses the true routing of this pass instead
  belady     furthest actual next use with the whole request known (lower bound)
gamma < 1 makes the use rate an exponentially decayed average over passes. '@warm' keeps the pool
and statistics across requests instead of starting each request cold.
Loads are counted per verification pass; prefill is not in the data.
"""
import heapq, json, multiprocessing, os, sys, time
import numpy as np

LAYERS, EXPERTS, KEYS = 48, 128, 48 * 128
LAYER_OF = np.repeat(np.arange(LAYERS), EXPERTS)
PRIOR, WEIGHT = 16.3 / 128, 2.0
D = {}

def load(path, limit, next_path=None):
    with np.load(path, allow_pickle=False) as d:
        splits = d['splits']; routing = d['routing']; prompts = d['prompt_ids']; passes = d['pass_indices']
        ranks = {h: d['rank_' + h] for h in ('old_ridge', 'new_ridge', 'new_mlp')}
    need = np.zeros((len(routing), KEYS), dtype=bool)                       # union over the 3 positions
    idx = (np.arange(LAYERS)[None, None, :, None] * EXPERTS + routing).reshape(len(routing), -1)
    np.put_along_axis(need, idx.astype(np.int64), True, axis=1)
    cal = splits == 'test'; q = {}
    for h, r in ranks.items():                                              # rank -> P(needed), from the test split
        keys = (np.arange(LAYERS)[None, :, None] * EXPERTS + r[cal]).reshape(cal.sum(), -1)
        hit = np.take_along_axis(need[cal], keys.astype(np.int64), axis=1).reshape(cal.sum(), LAYERS, -1)
        qr = hit.mean(axis=(0, 1)); tail = (need[cal].sum(axis=1).mean() / LAYERS - qr.sum()) / (EXPERTS - len(qr))
        q[h] = (qr, float(tail))
    val = np.flatnonzero(splits == os.environ.get('EVAL_SPLIT', 'validation')); reqs = []   # EVAL_SPLIT=test: held-out check (rank calibration then unused)
    nextq = None
    if next_path:                                                           # step14: P(used in pass n+1 | used / not used in pass n)
        with np.load(next_path, allow_pickle=False) as d2:
            assert (d2['prompt_ids'] == prompts).all() and (d2['pass_indices'] == passes).all()
            nextq = (d2['q_used'], d2['q_unused'])
    for p in list(dict.fromkeys(prompts[val].tolist()))[:limit]:
        i = val[prompts[val] == p]; i = i[np.argsort(passes[i])]
        reqs.append(dict(need=need[i], ranks={h: ranks[h][i].astype(np.int64) for h in ranks},
                         q=None if nextq is None else (nextq[0][i].astype(np.float64), nextq[1][i].astype(np.float64))))
    D.update(reqs=reqs, q=q)

def simulate(cap, rule, head, gamma, warm):
    reqs, q = D['reqs'], D['q']
    loads = uses = npass = 0
    def fresh():
        return (np.zeros(KEYS, bool), np.zeros(KEYS, np.int64), np.zeros(KEYS), np.zeros(LAYERS), [0], [0])
    resident, last, cnt, nexec, occupied, clock = fresh()
    for r in reqs:
        if not warm: resident, last, cnt, nexec, occupied, clock = fresh()
        for n in range(len(r['need'])):
            npass += 1
            need = r['need'][n]
            horizon = int(head[7:]) if head and head.startswith('horizon') else 0
            learned = head.split(':')[1] if head and head.startswith('next:') else None   # learned next-pass probabilities
            if learned:
                q1, q0 = r['q'][0][n], r['q'][1][n]
                if learned == 'rate': p0 = None                                  # this pass: no head, use the use rate
                elif learned == 'oracle0': p0 = need.astype(np.float64)
                else:
                    qr, tail = q[learned]; p0 = np.full(KEYS, tail)
                    p0[(np.arange(LAYERS)[:, None] * EXPERTS + r['ranks'][learned][n]).reshape(-1)] = np.tile(qr, LAYERS)
                p1_behind = np.where(need, q1, q0)
            if learned: pnow = None
            elif horizon:
                # True routing known for this pass and the next horizon-1 passes.
                window = r['need'][n:n + horizon]
                if len(window) < horizon: window = np.concatenate([window, np.zeros((horizon - len(window), KEYS), bool)])
                first0 = np.where(window.any(axis=0), window.argmax(axis=0), horizon)                    # first pass (0 = this one) that uses the key
                later = window[1:]
                first1 = np.where(later.any(axis=0), later.argmax(axis=0), horizon - 1) if horizon > 1 else np.zeros(KEYS, np.int64)
                pnow = None
            elif head == 'oracle': pnow = need.astype(np.float64)
            elif head:
                qr, tail = q[head]; pnow = np.full(KEYS, tail)
                pnow[(np.arange(LAYERS)[:, None] * EXPERTS + r['ranks'][head][n]).reshape(-1)] = np.tile(qr, LAYERS)
            else: pnow = None
            for l in range(LAYERS):
                lo = l * EXPERTS; want = need[lo:lo + EXPERTS]; keys = lo + np.flatnonzero(want)
                uses += len(keys)
                missing = keys[~resident[keys]]
                loads += len(missing)
                for k in missing:
                    if occupied[0] == cap:
                        mask = resident.copy(); mask[keys] = False            # current group is locked
                        if rule == 'lru': score = -last.astype(np.float64)
                        else:
                            p = (cnt + WEIGHT * PRIOR) / (nexec[LAYER_OF] + WEIGHT)
                            if rule == 'lfu': score = 1.0 / p
                            else:
                                d = np.where(np.arange(LAYERS) > l, np.arange(LAYERS) - l, LAYERS - (l - np.arange(LAYERS)))[LAYER_OF]
                                score = d + LAYERS * (1.0 / p - 1.0)
                                if learned:
                                    ahead = d + LAYERS * (1.0 - (p if p0 is None else p0)) * (1.0 + (1.0 - q0) / p)
                                    behind = d + LAYERS * (1.0 - p1_behind) / p
                                    score = np.where(LAYER_OF > l, ahead, behind)
                                elif horizon:
                                    tail = LAYERS * (1.0 / p - 1.0)
                                    ahead = np.where(first0 < horizon, d + LAYERS * first0, d + LAYERS * horizon + tail)
                                    behind = np.where(first1 < horizon - 1, d + LAYERS * first1, d + LAYERS * (horizon - 1) + tail)
                                    score = np.where(LAYER_OF > l, ahead, behind)
                                elif pnow is not None:
                                    future = LAYER_OF > l
                                    score = np.where(future, d + (1.0 - pnow) * LAYERS / p, score)
                        victim = int(np.where(mask, score, -np.inf).argmax())
                        resident[victim] = False; occupied[0] -= 1
                    resident[k] = True; occupied[0] += 1
                clock[0] += 1; last[keys] = clock[0]
                cnt[lo:lo + EXPERTS] = gamma * cnt[lo:lo + EXPERTS] + want
                nexec[l] = gamma * nexec[l] + 1
    return loads, uses, npass

def job(a):
    cap, rule, head, gamma, warm = a; t0 = time.time()
    loads, uses, npass = simulate(cap, rule, head, gamma, warm)
    name = rule + (f'+{head}' if head else '') + (f'/g{gamma}' if gamma != 1 else '') + ('@warm' if warm else '')
    return dict(slots=cap, policy=name, rule=rule, head=head, gamma=gamma, warm=warm, loads_per_pass=loads / npass, miss_ratio=loads / uses,
                passes=npass, seconds=round(time.time() - t0, 1))

if __name__ == '__main__':
    path, out = sys.argv[1], sys.argv[2]; caps = [int(x) for x in sys.argv[3].split(',')]
    limit = int(sys.argv[4]); procs = int(sys.argv[5])
    nextmode = len(sys.argv) > 6 and sys.argv[6] == 'next'
    load(path, limit, sys.argv[7] if nextmode else None)
    print('rank calibration P(needed) at ranks 1,4,8,12,16,24,32 and tail:', {h: ([round(float(qr[i]), 3) for i in (0, 3, 7, 11, 15, 23, 31)], round(t, 4)) for h, (qr, t) in D['q'].items()}, flush=True)
    variants = [('lru', None, 1, False), ('enu', None, .9, False), ('enu', 'next:rate', .9, False), ('enu', 'horizon2', .9, False)] if nextmode and len(sys.argv) > 8 and sys.argv[8] == 'heldout' else [('enu', 'next:' + v, .9, False) for v in sys.argv[8].split(',')] if nextmode and len(sys.argv) > 8 else [('enu', 'next:new_mlp', .9, False), ('enu', 'next:oracle0', .9, False), ('enu', None, .9, False), ('enu', 'horizon2', .9, False), ('lru', None, 1, False)] if nextmode else [('enu', f'horizon{h}', .9, False) for h in (1, 2, 3, 5, 10, 30)] if len(sys.argv) > 6 and sys.argv[6] == 'horizon' else [('lru', None, 1, False), ('lfu', None, 1, False), ('enu', None, 1, False), ('enu', None, .97, False), ('enu', None, .9, False), ('enu', None, .8, False),
                ('enu', 'new_mlp', 1, False), ('enu', 'new_ridge', 1, False), ('enu', 'old_ridge', 1, False), ('enu', 'oracle', 1, False),
                ('enu', 'new_mlp', .9, False), ('enu', 'oracle', .9, False),
                ('lru', None, 1, True), ('enu', None, 1, True), ('enu', None, .97, True), ('enu', None, .9, True), ('enu', 'new_mlp', .9, True)]
    jobs = [(cap, *v) for cap in caps for v in variants]
    rows = []
    with multiprocessing.get_context('fork').Pool(procs) as pool:
        for r in pool.imap_unordered(job, jobs):
            rows.append(r); print(f"{r['slots']:5d} {r['policy']:24s} loads/pass {r['loads_per_pass']:7.1f} miss {r['miss_ratio']:.3f} {r['seconds']:6.1f}s", flush=True)
    rows.sort(key=lambda r: (r['slots'], r['policy']))
    json.dump(dict(requests=len(D['reqs']), calibration={h: dict(rank=[float(x) for x in qr], tail=t) for h, (qr, t) in D['q'].items()}, rows=rows), open(out, 'w'), indent=1)
