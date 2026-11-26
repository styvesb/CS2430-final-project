"""Host bookkeeping cost versus cache size, plus a decision fingerprint, for whichever `residency`
package is first on sys.path (original tree or the prototype worktree).

Demand-only replay of recorded validation routing through the real scheduler/cache/async backend
with dummy 96-byte experts. `fingerprint` hashes the resident set and load/eviction counters after
every pass, so two code versions that make identical caching decisions produce identical hashes.
usage: script OUT.json CAPS(comma) MODE(fixed:N | budget:SECONDS)
"""
import hashlib, json, sys, time
import numpy as np, torch
import residency
from residency.cache import TorchExpertStore, ExpertCache
from residency.scheduler import ResidencyScheduler

CAPS = [int(c) for c in sys.argv[2].split(',')]
kind, value = sys.argv[3].split(':'); value = float(value); WARM = 6
with np.load('experiments/vpr_merged_20261106_v1/eagle3_expert_demand_v3.npz', allow_pickle=False) as d:
    mask = d['splits'] == 'validation'
    routing = d['routing'][mask].astype(np.int64); prompts = d['prompt_ids'][mask]; passes = d['pass_indices'][mask]
order = []
for p in list(dict.fromkeys(prompts.tolist()))[:6]:
    idx = np.flatnonzero(prompts == p); order.append(idx[np.argsort(passes[idx])])

def build(cap):
    a = torch.zeros((6144, 4, 8), dtype=torch.bfloat16).pin_memory(); b = torch.zeros((6144, 8, 2), dtype=torch.bfloat16).pin_memory()
    weights = {(l, e): (a[l * 128 + e], b[l * 128 + e]) for l in range(48) for e in range(128)}
    store = TorchExpertStore(weights, cap * (a[0].numel() * 2 + b[0].numel() * 2), device='cuda')
    cache = ExpertCache(store, transfer_backend=store.open_transfer_backend('async'))
    return ResidencyScheduler(cache, layers=48, experts=128, predicted_per_layer=0), cache

out = dict(residency=residency.__file__, mode=sys.argv[3], rows=[])
print('residency package:', residency.__file__)
for cap in CAPS:
    sched, cache = build(cap); digest = hashlib.sha256()
    per_pass = []; t_start = time.perf_counter(); done = False
    for idx in order:
        cache.drain_transfers(cold=True)
        for n, i in enumerate(idx):
            rt = routing[i]; loads0 = cache.loads; uses = 0
            t0 = time.perf_counter()
            sched.begin_pass(None)
            for layer in range(48):
                rows = [set(int(e) for e in rt[p, layer]) for p in range(3)]
                sched.prepare_layer(layer); start = 0
                while start < 3:
                    need = set(); end = start
                    while end < 3 and len(need | rows[end]) <= cap:
                        need |= rows[end]; end += 1
                    sched.ensure_experts(layer, sorted(need)); uses += len(need)
                    sched.release_experts(); start = end
                sched.finish_layer(layer)
            sched.end_pass()
            per_pass.append((n, time.perf_counter() - t0, cache.loads - loads0, uses))
            digest.update(repr((sorted(cache.resident.items()), cache.loads, cache.evictions, cache.hits, cache.misses)).encode())
            if (kind == 'fixed' and len(per_pass) >= value) or (kind == 'budget' and len(per_pass) >= 12 and time.perf_counter() - t_start > value):
                done = True; break
        if done: break
    torch.cuda.synchronize()
    steady = [x for x in per_pass if x[0] >= WARM] or per_pass
    host = float(np.mean([x[1] for x in steady])); loads = float(np.mean([x[2] for x in steady])); uses = float(np.mean([x[3] for x in steady]))
    m = sched.metrics; snap = cache.transfer_backend.lifecycle.snapshot()
    row = dict(slots=cap, passes=len(per_pass), host_ms_per_pass=host * 1e3, loads_per_pass=loads, uses_per_pass=uses,
               host_us_per_use=host / uses * 1e6, total_loads=cache.loads, total_evictions=cache.evictions,
               fingerprint=digest.hexdigest()[:16], acquire_s=m['demand_ready_wait_ns'] / 1e9, admit_s=m['mandatory_admission_ns'] / 1e9,
               victim_s=m['victim_selection_ns'] / 1e9, release_s=m['release_wait_ns'] / 1e9, total_s=float(sum(x[1] for x in per_pass)),
               lifecycle_counts=snap['counts'])
    out['rows'].append(row)
    print(f"{cap:5d} slots | {len(per_pass):4d} passes | host {host*1e3:7.1f} ms/pass | {loads:6.1f} loads/pass | {host/uses*1e6:6.1f} us/use | loads {cache.loads} evictions {cache.evictions} | fingerprint {row['fingerprint']}"
          f" | acquire {row['acquire_s']:5.1f}s admit {row['admit_s']:5.1f}s victim {row['victim_s']:4.1f}s release {row['release_s']:4.1f}s of {row['total_s']:5.1f}s", flush=True)
    del sched, cache; torch.cuda.empty_cache()
json.dump(out, open(sys.argv[1], 'w'), indent=2)
