"""CPU-only breakdown of *which* expert loads remain under each eviction rule (demand loading, cold start).

Every load is classified by how long ago the expert was last used in the same request:
  first    never used before in this request (no eviction rule can avoid it; only a warm pool can)
  gap1     used in the previous pass, evicted since
  gap2, gap3-4, gap5-9, gap10+   last used that many passes ago
and is also counted per layer and per pass position within the request.
Rules: lru, enu (decay 0.9), horizon30 (true routing known 30 passes ahead = lower bound).
Uses the same data and the same decision arithmetic as evict_sim.py (validation split by default).

usage: miss_anatomy.py head_rankings_val_test.npz out.json 768,992,1984 <request limit> <processes>
"""
import json, multiprocessing, sys, time
import numpy as np
import evict_sim as es

LAYERS, EXPERTS, KEYS, LAYER_OF, PRIOR, WEIGHT = es.LAYERS, es.EXPERTS, es.KEYS, es.LAYER_OF, es.PRIOR, es.WEIGHT
GAPS = ['first', 'gap1', 'gap2', 'gap3-4', 'gap5-9', 'gap10+']
POSITIONS = ['pass0', 'pass1-4', 'pass5-19', 'pass20+']

def gap_bucket(g):
    return 1 if g == 1 else 2 if g == 2 else 3 if g <= 4 else 4 if g <= 9 else 5

def pos_bucket(n):
    return 0 if n == 0 else 1 if n <= 4 else 2 if n <= 19 else 3

def simulate(cap, variant, gamma=0.9):
    reqs = es.D['reqs']
    by_gap = np.zeros(len(GAPS), np.int64); by_layer = np.zeros(LAYERS, np.int64)
    by_pos = np.zeros(len(POSITIONS), np.int64); pos_passes = np.zeros(len(POSITIONS), np.int64)
    use_gap = np.zeros(len(GAPS), np.int64)                                   # policy-independent: every use by reuse gap
    uses = npass = 0
    horizon = 30 if variant == 'horizon30' else 0
    for r in reqs:
        resident = np.zeros(KEYS, bool); last = np.zeros(KEYS, np.int64); cnt = np.zeros(KEYS); nexec = np.zeros(LAYERS)
        lastpass = np.full(KEYS, -1, np.int64); occupied = 0; clock = 0
        for n in range(len(r['need'])):
            npass += 1; need = r['need'][n]; pos_passes[pos_bucket(n)] += 1
            if horizon:
                window = r['need'][n:n + horizon]
                if len(window) < horizon: window = np.concatenate([window, np.zeros((horizon - len(window), KEYS), bool)])
                first0 = np.where(window.any(axis=0), window.argmax(axis=0), horizon)
                later = window[1:]
                first1 = np.where(later.any(axis=0), later.argmax(axis=0), horizon - 1)
            for l in range(LAYERS):
                lo = l * EXPERTS; want = need[lo:lo + EXPERTS]; keys = lo + np.flatnonzero(want)
                uses += len(keys)
                for k in keys:
                    use_gap[0 if lastpass[k] < 0 else gap_bucket(n - lastpass[k])] += 1
                missing = keys[~resident[keys]]
                by_layer[l] += len(missing); by_pos[pos_bucket(n)] += len(missing)
                for k in missing:
                    by_gap[0 if lastpass[k] < 0 else gap_bucket(n - lastpass[k])] += 1
                    if occupied == cap:
                        mask = resident.copy(); mask[keys] = False
                        if variant == 'lru': score = -last.astype(np.float64)
                        else:
                            p = (cnt + WEIGHT * PRIOR) / (nexec[LAYER_OF] + WEIGHT)
                            d = np.where(np.arange(LAYERS) > l, np.arange(LAYERS) - l, LAYERS - (l - np.arange(LAYERS)))[LAYER_OF]
                            score = d + LAYERS * (1.0 / p - 1.0)
                            if horizon:
                                tail = LAYERS * (1.0 / p - 1.0)
                                ahead = np.where(first0 < horizon, d + LAYERS * first0, d + LAYERS * horizon + tail)
                                behind = np.where(first1 < horizon - 1, d + LAYERS * first1, d + LAYERS * (horizon - 1) + tail)
                                score = np.where(LAYER_OF > l, ahead, behind)
                        victim = int(np.where(mask, score, -np.inf).argmax())
                        resident[victim] = False; occupied -= 1
                    resident[k] = True; occupied += 1
                clock += 1; last[keys] = clock; lastpass[keys] = n
                cnt[lo:lo + EXPERTS] = gamma * cnt[lo:lo + EXPERTS] + want
                nexec[l] = gamma * nexec[l] + 1
    return dict(passes=int(npass), uses=int(uses), loads=int(by_gap.sum()),
                loads_per_pass=float(by_gap.sum() / npass),
                loads_per_pass_by_gap={g: float(v / npass) for g, v in zip(GAPS, by_gap)},
                uses_per_pass_by_gap={g: float(v / npass) for g, v in zip(GAPS, use_gap)},
                loads_per_pass_by_layer=[float(v / npass) for v in by_layer],
                loads_per_pass_by_position={p: float(v / max(c, 1)) for p, v, c in zip(POSITIONS, by_pos, pos_passes)},
                passes_by_position={p: int(c) for p, c in zip(POSITIONS, pos_passes)})

def job(a):
    cap, variant = a; t0 = time.time()
    row = simulate(cap, variant); row.update(slots=cap, policy=variant, seconds=round(time.time() - t0, 1))
    return row

if __name__ == '__main__':
    path, out = sys.argv[1], sys.argv[2]; caps = [int(x) for x in sys.argv[3].split(',')]
    es.load(path, int(sys.argv[4]))
    jobs = [(cap, v) for cap in caps for v in ('lru', 'enu', 'horizon30')]
    rows = []
    with multiprocessing.get_context('fork').Pool(int(sys.argv[5])) as pool:
        for r in pool.imap_unordered(job, jobs):
            rows.append(r)
            print(f"{r['slots']:5d} {r['policy']:10s} loads/pass {r['loads_per_pass']:7.1f} | " +
                  ' '.join(f"{g} {v:6.1f}" for g, v in r['loads_per_pass_by_gap'].items()) + f" | {r['seconds']:.0f}s", flush=True)
    rows.sort(key=lambda r: (r['slots'], r['policy']))
    json.dump(dict(requests=len(es.D['reqs']), rows=rows), open(out, 'w'), indent=1)
    r = rows[0]
    print('uses per pass by reuse gap (policy-independent):', {g: round(v, 1) for g, v in r['uses_per_pass_by_gap'].items()})
    for r in rows:
        print(f"{r['slots']:5d} {r['policy']:10s} by position", {p: round(v, 1) for p, v in r['loads_per_pass_by_position'].items()},
              'layers 0-11/12-23/24-35/36-47', [round(sum(r['loads_per_pass_by_layer'][i:i + 12]), 1) for i in range(0, 48, 12)])
