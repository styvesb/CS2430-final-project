"""Host bookkeeping cost of the unmodified residency scheduler/cache/async backend versus cache size.

Replays recorded target routing (validation split) through the real ResidencyScheduler, ExpertCache
and async TransferBackend, demand-only, with tiny dummy expert tensors so that copy time and expert
computation are negligible. What remains is Python and CUDA-API bookkeeping per expert use.
No model is loaded; the runtime code is imported unmodified.
"""
import json, sys, time
import numpy as np, torch
from residency.cache import TorchExpertStore, ExpertCache
from residency.scheduler import ResidencyScheduler

CAPS = [int(c) for c in sys.argv[2].split(',')]
BUDGET_S, MIN_PASSES, WARM = float(sys.argv[3]), 12, 6
with np.load('experiments/vpr_merged_20261106_v1/eagle3_expert_demand_v3.npz', allow_pickle=False) as d:
    mask = d['splits'] == 'validation'
    routing = d['routing'][mask].astype(np.int64); prompts = d['prompt_ids'][mask]; passes = d['pass_indices'][mask]
order = []
for p in list(dict.fromkeys(prompts.tolist()))[:6]:
    idx = np.flatnonzero(prompts == p); order.append(idx[np.argsort(passes[idx])])

def build(cap):
    a = torch.zeros((6144, 4, 8), dtype=torch.bfloat16).pin_memory(); b = torch.zeros((6144, 8, 2), dtype=torch.bfloat16).pin_memory()
    weights = {(l, e): (a[l * 128 + e], b[l * 128 + e]) for l in range(48) for e in range(128)}
    slot_bytes = a[0].numel() * 2 + b[0].numel() * 2
    store = TorchExpertStore(weights, cap * slot_bytes, device='cuda')
    cache = ExpertCache(store, transfer_backend=store.open_transfer_backend('async'))
    return ResidencyScheduler(cache, layers=48, experts=128, predicted_per_layer=0), cache

out = dict(note='demand-only replay, dummy 96-byte experts, async backend, tracing off', rows=[])
for cap in CAPS:
    sched, cache = build(cap)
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
            if len(per_pass) >= MIN_PASSES and time.perf_counter() - t_start > BUDGET_S: done = True; break
        if done: break
    torch.cuda.synchronize()
    steady = [x for x in per_pass if x[0] >= WARM] or per_pass
    host = float(np.mean([x[1] for x in steady])); loads = float(np.mean([x[2] for x in steady])); uses = float(np.mean([x[3] for x in steady]))
    m = sched.metrics
    row = dict(slots=cap, passes_measured=len(per_pass), steady_passes=len(steady), host_s_per_pass=host,
               loads_per_pass=loads, uses_per_pass=uses, host_us_per_use=host / uses * 1e6,
               victim_selection_s_total=m['victim_selection_ns'] / 1e9, demand_ready_wait_s_total=m['demand_ready_wait_ns'] / 1e9,
               mandatory_admission_s_total=m['mandatory_admission_ns'] / 1e9, release_wait_s_total=m['release_wait_ns'] / 1e9,
               total_s=float(sum(x[1] for x in per_pass)))
    out['rows'].append(row)
    print(f"{cap:5d} slots | {len(per_pass):4d} passes | host {host*1e3:8.1f} ms/pass | {loads:6.1f} loads/pass | {host/uses*1e6:7.1f} us per expert use"
          f" | split of total: acquire {m['demand_ready_wait_ns']/1e9:6.1f}s admit {m['mandatory_admission_ns']/1e9:6.1f}s victim {m['victim_selection_ns']/1e9:6.1f}s release {m['release_wait_ns']/1e9:6.1f}s of {row['total_s']:6.1f}s", flush=True)
    del sched, cache; torch.cuda.empty_cache()
json.dump(out, open(sys.argv[1], 'w'), indent=2)
