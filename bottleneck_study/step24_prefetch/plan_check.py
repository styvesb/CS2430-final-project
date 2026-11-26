"""Check that VPR_PLAN_FAST plans prefetch exactly like the original planning code. CPU only, dummy 96-byte experts.
usage: plan_check.py OUT.json TRACE_DIR [REQUESTS]

Recorded routing (the runner's reference traces) is replayed through the real scheduler and cache twice per
configuration, once with the original planning and once with the fast path. Scores are the oracle ranking plus
Gaussian noise (an imperfect predictor); 'ties' rounds them so that many experts share a score. Compared: the
SHA-256 over every admission in order (pass, running layer, expert, victim, kind), and every scheduler counter
that is not a timer. The check also covers the score threshold (floor), which exists in both planning paths.
"""
import glob, hashlib, json, os, sys
import numpy as np, torch

L, E = 48, 128


def run(requests, cap, rule, budget, floor, tie, ties, fast):
    os.environ.update(VPR_EVICTION_RULE=rule, VPR_EVICTION_DECAY='0.9', VPR_EXPERT_PAGE_SLOTS='0', VPR_PLAN_FAST='1' if fast else '0')
    for name in ('VPR_PREFETCH_MIN_SCORE', 'VPR_PREFETCH_LOOKAHEAD'): os.environ.pop(name, None)
    from residency.cache import TorchExpertStore, ExpertCache
    from residency.scheduler import ResidencyScheduler
    from residency.oracle import ranked_scores
    a = torch.zeros((L * E, 4, 8), dtype=torch.bfloat16); b = torch.zeros((L * E, 8, 2), dtype=torch.bfloat16)
    weights = {(l, e): (a[l * E + e], b[l * E + e]) for l in range(L) for e in range(E)}
    store = TorchExpertStore(weights, cap * 96, device='cpu', pin_memory=False)
    cache = ExpertCache(store)
    s = ResidencyScheduler(cache, layers=L, experts=E, predicted_per_layer=budget)
    assert s.plan_fast == fast and store.capacity == cap
    s.prefetch_min_score = floor; s.score_tie_rule = tie
    digest = hashlib.sha256(); admit = s._admit; count = [0]

    def logged(key, victim, kind):
        count[0] += 1
        digest.update(repr((cache.tracker.pass_id, s.current, key, victim, kind)).encode())
        return admit(key, victim, kind)
    s._admit = logged
    rng = np.random.default_rng(2430); passes = 0
    for routing in requests:                                   # one request after another, cache kept (decisions only)
        for rows in routing:
            scores = ranked_scores(rows).astype(np.float64) + rng.normal(0, 20, (L, E))
            if ties: scores = np.round(scores / 8)
            s.begin_pass(scores); passes += 1
            for layer in range(L):
                need = sorted({int(e) for row in rows[layer] for e in row})
                s.prepare_layer(layer); s.ensure_experts(layer, need); s.release_experts(); s.finish_layer(layer)
            s.end_pass()
    m = s.metrics
    return dict(passes=passes, admissions=count[0], digest=digest.hexdigest(), loads=cache.loads, hits=cache.hits, misses=cache.misses,
                evictions=cache.evictions, counters={k: v for k, v in m.items() if not k.endswith('_ns')},
                planning_control_ms_per_pass=m['planning_control_ns'] / 1e6 / passes, ranking_ms_per_pass=m['prediction_ranking_ns'] / 1e6 / passes)


def main():
    out, directory = sys.argv[1], sys.argv[2]; limit = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    requests = []
    for path in sorted(glob.glob(os.path.join(directory, '*.jsonl')))[:limit]:
        requests.append([r['routing'] for r in (json.loads(line) for line in list(open(path))[1:])])
    import residency
    print('residency package:', residency.__file__, '| requests', len(requests), '| passes', sum(map(len, requests)))
    # (The CPU fixture's free-slot search is quadratic in the pool size, so the pool sizes here stay moderate.)
    configs = [(cap, rule, budget, floor, 'expert_id', ties) for cap in (64, 768) for rule in ('lru', 'enu')
               for budget, floor, ties in ((8, None, True), (24, 100.0, False))]
    configs += [(768, 'lru', 8, None, 'resident', True), (768, 'enu', 8, None, 'resident', False), (768, 'enu', 24, 12.0, 'expert_id', True),
                (1280, 'enu', 24, 100.0, 'expert_id', False)]
    results = []; failed = 0
    for cap, rule, budget, floor, tie, ties in configs:
        slow = run(requests, cap, rule, budget, floor, tie, ties, False); fast = run(requests, cap, rule, budget, floor, tie, ties, True)
        same = all(slow[k] == fast[k] for k in ('passes', 'admissions', 'digest', 'loads', 'hits', 'misses', 'evictions', 'counters'))
        failed += not same
        print(f"slots {cap:5d} rule {rule:3s} budget {budget:2d} floor {str(floor):5s} tie {tie:9s} tied scores {str(ties):5s} | admissions {slow['admissions']:6d} "
              f"speculative {slow['counters']['speculative_loads']:5d} skipped resident {slow['counters']['skipped_resident']:6d} | planning host ms/pass "
              f"{slow['planning_control_ms_per_pass']:6.2f} -> {fast['planning_control_ms_per_pass']:6.2f} | {'IDENTICAL' if same else 'DIFFERENT'}", flush=True)
        results.append(dict(slots=cap, rule=rule, budget=budget, floor=floor, tie_rule=tie, tied_scores=ties, identical=same, original=slow, fast=fast))
    json.dump(dict(residency=residency.__file__, configurations=len(configs), different=failed, results=results), open(out, 'w'), indent=1)
    print('ALL IDENTICAL' if not failed else f'{failed} CONFIGURATIONS DIFFER')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
