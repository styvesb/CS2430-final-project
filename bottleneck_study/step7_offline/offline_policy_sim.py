"""CPU-only replay of the residency scheduler's decisions (no model, no GPU, no timing).

Counts expert loads for one shared slot pool, cold at each request start, under:
  lru      demand only (the scheduler with no predictions)
  guided   the scheduler's prediction-guided policy: per layer the top-K ranked experts are
           "selected"; selected experts of layers still to run are never LRU victims; selected
           experts of the next L layers are prefetched (speculative loads)
  belady   furthest-next-use eviction with the whole request known (lower bound on loads)
Rankings come from the exported heads (old_ridge, new_ridge, new_mlp) or from the pass's true routing
(oracle: experts ordered by how many of the 3 positions use them, as residency.oracle.ranked_scores).
Simplifications versus the runtime: prefill passes are not in the data; every pass has a prediction;
within a layer the three positions form one group (true whenever the pool has >= 24 slots).
"""
import heapq, json, sys, time
from collections import OrderedDict
import multiprocessing
import numpy as np

LAYERS = 48

def oracle_rank(routing):
    """routing (3,48,8) -> (48,TOP) expert ids ordered like oracle.ranked_scores."""
    out = np.empty((LAYERS, 32), dtype=np.int64)
    for layer in range(LAYERS):
        rows = routing[:, layer, :]
        counts = np.bincount(rows.reshape(-1), minlength=128)
        first = {}
        for p in range(2, -1, -1):
            for e in rows[p]: first[int(e)] = p
        order = sorted(range(128), key=lambda e: (-int(counts[e]), first.get(e, 3), e))
        out[layer] = order[:32]
    return out

def run_guided(requests, cap, K, L, rule='lru', warm=False):
    """requests: list of (routing[n,3,48,8], rank[n,48,TOP] or None). Returns counters.
    rule='lfu': the default victim is the resident with the fewest demand uses so far (oldest touch
    breaking ties) instead of the least recently used; protections for selected experts are unchanged.
    warm=True: the cache (and use counts) carry over from one request to the next."""
    c = dict(passes=0, uses=0, hits=0, mandatory=0, speculative=0, spec_used=0, spec_wasted=0, hits_on_spec=0)
    recency = OrderedDict(); freq = {}; stamp = {}; heap = []; clock = [0]
    lheaps = [[] for _ in range(LAYERS)]; seen = [0]      # 'enu': per-layer heaps of (uses, stamp, key); passes seen
    PRIOR, WEIGHT = 16.3 / 128, 2.0
    for routing, ranks in requests:
        if not warm:
            c['spec_wasted'] += sum(1 for o in recency.values() if o == 's')
            recency = OrderedDict(); freq = {}; stamp = {}; heap = []   # key -> origin ('m', 's' unused speculative, 'u' used speculative)
            lheaps = [[] for _ in range(LAYERS)]; seen = [0]
        for n in range(len(routing)):
            c['passes'] += 1; seen[0] += 1
            need = [sorted({l * 128 + int(e) for e in routing[n, :, l, :].reshape(-1)}) for l in range(LAYERS)]
            if K:
                sel = [[l * 128 + int(e) for e in ranks[n, l, :K]] for l in range(LAYERS)]
                value = {k: (1, -l, -i) for l in range(LAYERS) for i, k in enumerate(sel[l])}
            else:
                sel, value = None, {}
            state = dict(current=0)

            def val(k):
                v = value.get(k)
                return v if v is not None and (k >> 7) >= state['current'] else (0, 0, 0)

            def victim(locked, protected, mandatory):
                cur = state['current']
                if rule == 'enu':
                    # Expected layers until next use = layers until that layer runs again
                    # + 48 * (expected further passes until the expert is used, from its use rate).
                    best, best_score = None, -1.0
                    for l in range(LAYERS):
                        h = lheaps[l]; held = []; cand = None
                        while h:
                            item = h[0]; k = item[2]
                            if k not in recency or stamp.get(k) != item[1]: heapq.heappop(h); continue
                            if k in locked or (k in value and (k >> 7) >= cur): held.append(heapq.heappop(h)); continue
                            cand = item; break
                        for item in held: heapq.heappush(h, item)
                        if cand is None: continue
                        d = l - cur if l > cur else LAYERS - (cur - l)
                        p = (cand[0] + WEIGHT * PRIOR) / (seen[0] + WEIGHT)
                        score = d + LAYERS * (1.0 / p - 1.0)
                        if score > best_score: best, best_score = cand[2], score
                    if best is not None: return best
                elif rule == 'lfu':
                    held, found = [], None
                    while heap:
                        item = heapq.heappop(heap); k = item[2]
                        if k not in recency or stamp.get(k) != item[1]: continue
                        held.append(item)
                        if k in locked or (k in value and (k >> 7) >= cur): continue
                        found = k; break
                    for item in held: heapq.heappush(heap, item)
                    if found is not None: return found
                else:
                    for k in recency:
                        if k in locked: continue
                        if k in value and (k >> 7) >= cur: continue
                        return k
                cands = [k for k in recency if k not in locked and (mandatory or k not in protected)]
                if not cands: return None
                order = {k: i for i, k in enumerate(recency)}
                return min(cands, key=lambda k: (k in protected, val(k), order[k], k))

            def evict(k):
                if recency.pop(k) == 's': c['spec_wasted'] += 1

            def advance():
                if not K: return set()
                cur = state['current']
                window = range(cur, min(cur + L, LAYERS))
                protected = {k for l in window for k in sel[l]}
                for l in window:
                    for k in sel[l]:
                        if k in recency: continue
                        if len(recency) == cap:
                            v = victim((), protected, False)
                            if v is None or val(v) >= val(k): continue
                            evict(v)
                        recency[k] = 's'; c['speculative'] += 1
                        if rule != 'lru':
                            clock[0] += 1; stamp[k] = clock[0]
                            heapq.heappush(heap if rule == 'lfu' else lheaps[k >> 7], (freq.get(k, 0), clock[0], k))
                return protected

            protected = advance()
            for l in range(LAYERS):
                protected = advance()                                  # prepare_layer
                locked = set(need[l])
                for k in need[l]:
                    c['uses'] += 1
                    origin = recency.get(k)
                    if origin is not None:
                        c['hits'] += 1
                        if origin != 'm': c['hits_on_spec'] += 1
                        if origin == 's': recency[k] = 'u'; c['spec_used'] += 1
                    else:
                        if len(recency) == cap: evict(victim(locked, protected, True))
                        recency[k] = 'm'; c['mandatory'] += 1
                        if rule != 'lru':
                            clock[0] += 1; stamp[k] = clock[0]
                            heapq.heappush(heap if rule == 'lfu' else lheaps[k >> 7], (freq.get(k, 0), clock[0], k))
                for k in need[l]:                                      # release: touch used keys
                    recency.move_to_end(k)
                    if rule != 'lru':
                        clock[0] += 1; freq[k] = freq.get(k, 0) + 1; stamp[k] = clock[0]
                        heapq.heappush(heap if rule == 'lfu' else lheaps[k >> 7], (freq[k], clock[0], k))
                state['current'] = l + 1
                protected = advance()                                  # finish_layer
    c['spec_wasted'] += sum(1 for o in recency.values() if o == 's')
    c['loads'] = c['mandatory'] + c['speculative']
    return c

def run_belady(requests, cap):
    c = dict(passes=0, uses=0, hits=0, mandatory=0, speculative=0, spec_used=0, spec_wasted=0, hits_on_spec=0)
    INF = 1 << 60
    for routing, _ in requests:
        groups = [sorted({l * 128 + int(e) for e in routing[n, :, l, :].reshape(-1)}) for n in range(len(routing)) for l in range(LAYERS)]
        c['passes'] += len(routing)
        uses = {}
        for g, keys in enumerate(groups):
            for k in keys: uses.setdefault(k, []).append(g)
        pointer = {k: 0 for k in uses}
        resident, heap = {}, []                    # key -> next use; heap of (-next use, key)
        for g, keys in enumerate(groups):
            current = set(keys)
            for k in keys:
                c['uses'] += 1
                pointer[k] += 1
                nxt = uses[k][pointer[k]] if pointer[k] < len(uses[k]) else INF
                if k in resident: c['hits'] += 1
                else:
                    c['mandatory'] += 1
                    if len(resident) == cap:
                        skipped = []
                        while True:
                            neg, v = heapq.heappop(heap)
                            if resident.get(v) != -neg: continue        # stale entry
                            if v in current: skipped.append((neg, v)); continue
                            break
                        del resident[v]
                        for item in skipped: heapq.heappush(heap, item)
                resident[k] = nxt; heapq.heappush(heap, (-nxt, k))
    c['loads'] = c['mandatory']
    return c

def run_lfu(requests, cap):
    """Demand only; victim = fewest uses so far in this request, oldest touch breaking ties."""
    c = dict(passes=0, uses=0, hits=0, mandatory=0, speculative=0, spec_used=0, spec_wasted=0, hits_on_spec=0)
    for routing, _ in requests:
        freq, stamp, resident, heap, clock = {}, {}, set(), [], 0
        for n in range(len(routing)):
            c['passes'] += 1
            for l in range(LAYERS):
                keys = sorted({l * 128 + int(e) for e in routing[n, :, l, :].reshape(-1)}); current = set(keys)
                for k in keys:
                    c['uses'] += 1
                    if k in resident: c['hits'] += 1
                    else:
                        c['mandatory'] += 1
                        if len(resident) == cap:
                            skipped = []
                            while True:
                                f, t, v = heapq.heappop(heap)
                                if v not in resident or stamp[v] != t: continue
                                if v in current: skipped.append((f, t, v)); continue
                                break
                            resident.discard(v)
                            for item in skipped: heapq.heappush(heap, item)
                        resident.add(k)
                    clock += 1; freq[k] = freq.get(k, 0) + 1; stamp[k] = clock
                    heapq.heappush(heap, (freq[k], clock, k))
    c['loads'] = c['mandatory']
    return c

DATA = {}
def load(path, split, limit):
    with np.load(path, allow_pickle=False) as d:
        mask = d['splits'] == split
        routing = d['routing'][mask].astype(np.int64); prompts = d['prompt_ids'][mask]; passes = d['pass_indices'][mask]
        ranks = {h: d['rank_' + h][mask].astype(np.int64) for h in ('old_ridge', 'new_ridge', 'new_mlp')}
    reqs = []
    for p in list(dict.fromkeys(prompts.tolist()))[:limit]:
        idx = np.flatnonzero(prompts == p); idx = idx[np.argsort(passes[idx])]
        r = routing[idx]
        entry = dict(routing=r, oracle=np.stack([oracle_rank(x) for x in r]))
        for h in ranks: entry[h] = ranks[h][idx]
        reqs.append(entry)
    return reqs

def job(args):
    policy, cap, K, L = args
    name = policy; warm = policy.endswith('@warm'); policy = policy.replace('@warm', '')
    evict = 'lfu' if policy.endswith('+lfu') or policy == 'lfu' else 'enu' if policy.endswith('+enu') or policy == 'enu' else 'lru'
    policy = policy.replace('+lfu', '').replace('+enu', '')
    reqs = DATA['reqs']; t0 = time.time()
    if policy == 'belady': c = run_belady([(r['routing'], None) for r in reqs], cap)
    elif policy in ('lru', 'lfu', 'enu'): c = run_guided([(r['routing'], None) for r in reqs], cap, 0, 0, evict, warm)
    else: c = run_guided([(r['routing'], r[policy]) for r in reqs], cap, K, L, evict, warm)
    c.update(policy=name, slots=cap, K=K, L=L, seconds=round(time.time() - t0, 1),
             loads_per_pass=c['loads'] / c['passes'], mandatory_per_pass=c['mandatory'] / c['passes'],
             speculative_per_pass=c['speculative'] / c['passes'], wasted_per_pass=c['spec_wasted'] / c['passes'])
    return c

if __name__ == '__main__':
    path, split, out = sys.argv[1], sys.argv[2], sys.argv[3]
    caps = [int(x) for x in sys.argv[4].split(',')]; Ks = [int(x) for x in sys.argv[5].split(',')]; Ls = [int(x) for x in sys.argv[6].split(',')]
    limit = int(sys.argv[7]) if len(sys.argv) > 7 else 10**9
    DATA['reqs'] = load(path, split, limit)
    rules = sys.argv[9].split(',') if len(sys.argv) > 9 else ['lru', 'lfu']
    heads = sys.argv[10].split(',') if len(sys.argv) > 10 else ['oracle', 'new_mlp', 'new_ridge', 'old_ridge']
    jobs = [(p + w, cap, 0, 0) for cap in caps for p in rules for w in ('', '@warm')] + [('belady', cap, 0, 0) for cap in caps if 'lru' in rules]
    jobs += [(h + ('' if e == 'lru' else '+' + e), cap, K, L) for cap in caps for h in heads for e in rules for K in Ks for L in Ls]
    with multiprocessing.get_context('fork').Pool(int(sys.argv[8]) if len(sys.argv) > 8 else 18) as pool:
        rows = []
        for r in pool.imap_unordered(job, jobs):
            rows.append(r)
            print(f"{r['policy']:14s} {r['slots']:5d} K{r['K']:<2d} L{r['L']:<2d} loads/pass {r['loads_per_pass']:7.1f} mandatory {r['mandatory_per_pass']:7.1f} spec {r['speculative_per_pass']:6.1f} wasted {r['wasted_per_pass']:6.1f} {r['seconds']:5.1f}s", flush=True)
    rows.sort(key=lambda r: (r['slots'], r['policy'], r['K'], r['L']))
    json.dump(dict(split=split, requests=len(DATA['reqs']), rows=rows), open(out, 'w'), indent=1)
