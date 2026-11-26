"""CPU-only cache simulation: expert loads per verification pass versus cache capacity.

Replays recorded target routing (validation split of the merged dataset) through one global
LRU pool of C expert slots, cold at each request start, in layer order, mirroring the
demand-only scheduler (LRU victim; token groups chunked when a layer's union exceeds C).
Prefill routing is not in the dataset, so prefill loads are excluded. No model, no GPU.
"""
import json, sys, time
from collections import OrderedDict
import numpy as np

COPY_MS = 0.7046          # measured GPU copy time per expert (C4E profiler capture, 13.39 GB/s)
SPLIT = sys.argv[2] if len(sys.argv) > 2 else 'validation'
CAPS = [8, 16, 32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 2560, 3072, 4096, 6144]

with np.load('experiments/vpr_merged_20261106_v1/eagle3_expert_demand_v3.npz', allow_pickle=False) as d:
    mask = d['splits'] == SPLIT
    routing = d['routing'][mask].astype(np.int32)          # (N, 3, 48, 8)
    prompts = d['prompt_ids'][mask]; passes = d['pass_indices'][mask]; tpos = d['target_positions'][mask]

requests = []
for p in dict.fromkeys(prompts.tolist()):
    idx = np.flatnonzero(prompts == p); idx = idx[np.argsort(passes[idx])]
    requests.append(idx)
n_pass = sum(len(r) for r in requests)
adv = np.concatenate([np.diff(tpos[r]) for r in requests if len(r) > 1])

def simulate(cap, positions):
    loads = accesses = 0
    for idx in requests:
        lru = OrderedDict()
        for i in idx:
            rt = routing[i]
            for layer in range(48):
                rows = [set((layer << 7) | int(e) for e in rt[p, layer]) for p in positions]
                start = 0
                while start < len(rows):
                    need = set(); end = start
                    while end < len(rows) and len(need | rows[end]) <= cap:
                        need |= rows[end]; end += 1
                    for k in need:
                        accesses += 1
                        if k in lru: continue
                        loads += 1
                        if len(lru) >= cap:
                            for victim in lru:                      # oldest first, never the current group
                                if victim not in need: break
                            del lru[victim]
                        lru[k] = None
                    for k in need: lru.move_to_end(k)
                    start = end
    return loads, accesses

out = dict(split=SPLIT, requests=len(requests), passes=n_pass, copy_ms_per_expert=COPY_MS,
           mean_token_advance_per_pass=float(adv.mean()), rows=[])
t0 = time.time()
for cap in CAPS:
    l3, a3 = simulate(cap, (0, 1, 2)); l1, a1 = simulate(cap, (0,))
    row = dict(slots=cap, gpu_GiB=cap * 9 / 1024, share_of_experts=cap / 6144,
               spec_loads_per_pass=l3 / n_pass, spec_uses_per_pass=a3 / n_pass, spec_miss_ratio=l3 / a3,
               spec_copy_s_per_pass=l3 / n_pass * COPY_MS / 1e3,
               single_loads_per_pass=l1 / n_pass, single_uses_per_pass=a1 / n_pass, single_miss_ratio=l1 / a1,
               single_copy_s_per_pass=l1 / n_pass * COPY_MS / 1e3)
    out['rows'].append(row)
    print(f"{cap:5d} slots {row['gpu_GiB']:6.2f} GiB | 3-position: {row['spec_loads_per_pass']:7.1f} loads/pass miss {row['spec_miss_ratio']:.3f} copy {row['spec_copy_s_per_pass']*1e3:6.1f} ms"
          f" | 1-position: {row['single_loads_per_pass']:6.1f} loads/pass miss {row['single_miss_ratio']:.3f} copy {row['single_copy_s_per_pass']*1e3:6.1f} ms | {time.time()-t0:5.0f}s", flush=True)
json.dump(out, open(sys.argv[1], 'w'), indent=2)
print('requests', len(requests), 'passes', n_pass, 'mean token advance per pass %.3f' % adv.mean())
