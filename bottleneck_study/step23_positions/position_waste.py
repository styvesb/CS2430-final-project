"""How much expert loading goes to draft tokens that are rejected? CPU-only, from recorded routing traces.
usage: position_waste.py NAME=TRACE_DIR [NAME=TRACE_DIR ...] [--slots 512,768,992,1984,2976]

A trace file (written by the runner's 'record' reference request, one per prompt) holds, for every verification
pass, the expert IDs of each of the 3 positions in each of the 48 layers, and the pass's first target position.
Position 0 is the last accepted token; positions 1 and 2 are the two draft tokens. The number of draft tokens a
pass accepted is the next pass's start minus this pass's start minus 1 (0, 1 or 2). Positions up to the accepted
count are 'useful' (their output is kept); the rest were computed for a rejected draft token.

Cache model: one shared pool, cold at the start of each request, the runtime's expected-next-use eviction rule
(decay 0.9) or LRU, no prefetch. Prefill is not in the traces, so loads are for decode passes only.
"""
import glob, json, os, sys
import numpy as np

LAYERS, EXPERTS, KEYS = 48, 128, 48 * 128
LAYER_OF = np.repeat(np.arange(LAYERS), EXPERTS)
PRIOR, WEIGHT, DECAY = 16.3 / 128, 2.0, 0.9
DIST = np.where(np.arange(LAYERS)[None, :] > np.arange(LAYERS)[:, None], np.arange(LAYERS)[None, :] - np.arange(LAYERS)[:, None],
                LAYERS - (np.arange(LAYERS)[:, None] - np.arange(LAYERS)[None, :]))[:, LAYER_OF].astype(np.float64)


def read(directory):
    requests = []
    for path in sorted(glob.glob(os.path.join(directory, '*.jsonl'))):
        rows = [json.loads(line) for line in open(path)][1:]
        routing = np.array([r['routing'] for r in rows])                      # [pass, layer, position, 8]
        starts = [r['semantic']['target_start'] for r in rows]
        accepted = [b - a - 1 for a, b in zip(starts, starts[1:])]
        assert routing.shape[1:] == (LAYERS, 3, 8) and all(0 <= a <= 2 for a in accepted), path
        # The last pass's outcome is not in the trace; drop it so every pass has a known accepted count.
        requests.append(dict(id=os.path.basename(path)[:-6], routing=routing[:-1], accepted=np.array(accepted)))
    return requests


def masks(routing, positions):
    """Boolean [layer*128+expert] mask of the experts the given positions use in one pass."""
    need = np.zeros(KEYS, bool)
    for p in positions:
        need[(np.arange(LAYERS)[:, None] * EXPERTS + routing[:, p, :]).reshape(-1)] = True
    return need


def simulate(passes, cap, rule):
    """passes: list of (need_all, need_useful) masks. Returns counters. Cold start."""
    resident = np.zeros(KEYS, bool); last = np.zeros(KEYS); cnt = np.zeros(KEYS); runs = np.zeros(LAYERS)
    flagged = np.zeros(KEYS, bool)          # loaded for a rejected position only, not yet used by a useful position
    occupied = clock = 0
    c = dict(loads=0, loads_useful=0, loads_rejected_only=0, rescued=0, wasted=0, uses=0, uses_useful=0)
    for need_all, need_useful in passes:
        for l in range(LAYERS):
            lo = l * EXPERTS; block = slice(lo, lo + EXPERTS)
            keys = lo + np.flatnonzero(need_all[block]); useful = need_useful[keys]
            c['uses'] += len(keys); c['uses_useful'] += int(useful.sum())
            hit_useful = keys[useful & resident[keys] & flagged[keys]]
            c['rescued'] += len(hit_useful); flagged[hit_useful] = False
            for k, u in zip(keys, useful):
                if resident[k]: continue
                if occupied == cap:
                    mask = resident.copy(); mask[keys] = False
                    if rule == 'lru': score = -last
                    else: score = DIST[l] + LAYERS * (1.0 / ((cnt + WEIGHT * PRIOR) / (runs[LAYER_OF] + WEIGHT)) - 1.0)
                    victim = int(np.where(mask, score, -np.inf).argmax())
                    resident[victim] = False; occupied -= 1
                    if flagged[victim]: c['wasted'] += 1; flagged[victim] = False
                resident[k] = True; occupied += 1; c['loads'] += 1
                if u: c['loads_useful'] += 1
                else: c['loads_rejected_only'] += 1; flagged[k] = True
            clock += 1; last[keys] = clock
            cnt[block] = DECAY * cnt[block] + need_all[block]; runs[l] = DECAY * runs[l] + 1
    c['unresolved_at_end'] = int(flagged.sum())
    return c


def main():
    args = sys.argv[1:]; slots = [512, 768, 992, 1984, 2976]
    if '--slots' in args:
        i = args.index('--slots'); slots = [int(x) for x in args[i + 1].split(',')]; del args[i:i + 2]
    out = {}
    for spec in args:
        name, directory = spec.split('=', 1); reqs = read(directory)
        acc = np.concatenate([r['accepted'] for r in reqs]); n = len(acc)
        print(f"\n=== {name}: {len(reqs)} requests, {n} verification passes with a known outcome")
        dist = [float((acc == a).mean()) for a in (0, 1, 2)]
        tokens = float(acc.mean() + 1)
        print(f"accepted draft tokens per pass: 0 -> {dist[0]:.3f}, 1 -> {dist[1]:.3f}, 2 -> {dist[2]:.3f}; mean {acc.mean():.3f} of 2 "
              f"({acc.mean() / 2:.1%} of draft tokens); output tokens per pass {tokens:.3f}; "
              f"P(first accepted) {1 - dist[0]:.3f}, P(second | first) {dist[2] / (1 - dist[0]):.3f}")
        print(f"positions computed for a rejected token: {(2 - acc.mean()) / 3:.1%} of all positions")
        # expert uses per pass (distinct experts per layer, summed over layers)
        u_all = u_useful = u_p0 = u_rej = 0.0; nextstats = np.zeros((3, 2))
        for r in reqs:
            R, A = r['routing'], r['accepted']
            prev = None
            for i in range(len(R)):
                all_ = masks(R[i], (0, 1, 2)); useful = masks(R[i], range(A[i] + 1))
                u_all += all_.sum(); u_useful += useful.sum(); u_p0 += masks(R[i], (0,)).sum(); u_rej += (all_ & ~useful).sum()
                if prev is not None:
                    pa, pu = prev                                    # previous pass: all, useful
                    for j, group in enumerate((pu, pa & ~pu, ~pa)):  # used by a useful position / rejected only / not used
                        nextstats[j] += (int((group & all_).sum()), int(group.sum()))
                prev = (all_, useful)
        print(f"distinct expert uses per pass: all 3 positions {u_all / n:.1f}; useful positions only {u_useful / n:.1f}; "
              f"position 0 alone {u_p0 / n:.1f}; used only by rejected positions {u_rej / n:.1f} ({u_rej / u_all:.1%})")
        print(f"per output token: {u_all / n / tokens:.1f} distinct uses with speculation as run; {u_useful / n / tokens:.1f} if only useful positions were computed")
        labels = ('used by a useful position', 'used only by a rejected position', 'not used')
        print('P(needed by the next pass | this pass: ...): ' + '; '.join(f"{lab} {a / b:.3f}" for lab, (a, b) in zip(labels, nextstats)))
        out[name] = dict(requests=len(reqs), passes=n, accepted_distribution=dist, tokens_per_pass=tokens,
                         uses_per_pass=dict(all=u_all / n, useful=u_useful / n, position0=u_p0 / n, rejected_only=u_rej / n),
                         next_pass_need=dict(zip(labels, (nextstats[:, 0] / nextstats[:, 1]).tolist())), cache={})
        print(f"{'slots':>5s} {'rule':4s} | {'loads/pass':>10s} {'for useful':>10s} {'rej. only':>9s} {'share':>6s} | of rejected-only loads: {'used later':>10s} {'evicted unused':>14s} | "
              f"{'loads/token':>11s} | useful positions only: {'loads/pass':>10s} {'loads/token':>11s} {'saving':>7s} | one token per pass: {'loads/token':>11s}")
        for cap in slots:
            for rule in ('enu', 'lru'):
                tot = dict(); only = dict(); serial = dict()
                for r in reqs:
                    R, A = r['routing'], r['accepted']
                    full = [(masks(R[i], (0, 1, 2)), masks(R[i], range(A[i] + 1))) for i in range(len(R))]
                    for k, v in simulate(full, cap, rule).items(): tot[k] = tot.get(k, 0) + v
                    # Same passes, rejected positions not computed (what a perfect acceptance oracle would allow).
                    for k, v in simulate([(u, u) for _, u in full], cap, rule).items(): only[k] = only.get(k, 0) + v
                    # Every useful position as its own pass: the token sequence without speculation.
                    single = [(m, m) for i in range(len(R)) for m in (masks(R[i], (p,)) for p in range(A[i] + 1))]
                    for k, v in simulate(single, cap, rule).items(): serial[k] = serial.get(k, 0) + v
                T = n * tokens; rej = max(tot['loads_rejected_only'], 1)
                print(f"{cap:5d} {rule:4s} | {tot['loads'] / n:10.1f} {tot['loads_useful'] / n:10.1f} {tot['loads_rejected_only'] / n:9.1f} {tot['loads_rejected_only'] / tot['loads']:6.1%} | "
                      f"{'':23s} {tot['rescued'] / rej:10.1%} {tot['wasted'] / rej:14.1%} | {tot['loads'] / T:11.1f} | {'':22s} {only['loads'] / n:10.1f} {only['loads'] / T:11.1f} "
                      f"{1 - only['loads'] / tot['loads']:7.1%} | {'':19s} {serial['loads'] / T:11.1f}")
                out[name]['cache'][f'{cap}|{rule}'] = dict(as_run=tot, useful_positions_only=only, one_token_per_pass=serial, tokens=T)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'position_waste.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
