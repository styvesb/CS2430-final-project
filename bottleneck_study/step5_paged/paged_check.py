"""Paged slot pool check with dummy experts (no model): replay recorded validation routing through
the real scheduler/cache/async backend with VPR_EXPERT_PAGE_SLOTS set, and compare against an
independent per-page LRU simulation. Also asserts the page invariants after every pass.
usage: script OUT.json PAGES PAGE_SLOTS PASSES
"""
import json, os, sys, time
from collections import OrderedDict
pages, page_slots, limit = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
os.environ['VPR_EXPERT_PAGE_SLOTS'] = str(page_slots) if pages > 1 else '0'
import numpy as np, torch
import residency
from residency.cache import TorchExpertStore, ExpertCache
from residency.scheduler import ResidencyScheduler

with np.load('experiments/vpr_merged_20261106_v1/eagle3_expert_demand_v3.npz', allow_pickle=False) as d:
    mask = d['splits'] == 'validation'
    routing = d['routing'][mask].astype(np.int64); prompts = d['prompt_ids'][mask]; passes = d['pass_indices'][mask]
order = []
for p in list(dict.fromkeys(prompts.tolist()))[:6]:
    idx = np.flatnonzero(prompts == p); order.append(idx[np.argsort(passes[idx])])

cap = pages * page_slots
a = torch.zeros((6144, 4, 8), dtype=torch.bfloat16).pin_memory(); b = torch.zeros((6144, 8, 2), dtype=torch.bfloat16).pin_memory()
weights = {(l, e): (a[l * 128 + e], b[l * 128 + e]) for l in range(48) for e in range(128)}
store = TorchExpertStore(weights, cap * 96, device='cuda')
assert store.capacity == cap and store.pages == pages and store.page_slots == page_slots
cache = ExpertCache(store, transfer_backend=store.open_transfer_backend('async'))
sched = ResidencyScheduler(cache, layers=48, experts=128, predicted_per_layer=0)

sim = [OrderedDict() for _ in range(pages)]; sim_loads = 0
rows_out = []; done = 0; t_all = time.perf_counter()
for idx in order:
    cache.drain_transfers(cold=True); sim = [OrderedDict() for _ in range(pages)]
    for i in idx:
        rt = routing[i]; l0 = cache.loads; s0 = sim_loads; t0 = time.perf_counter()
        sched.begin_pass(None)
        for layer in range(48):
            need = sorted({int(e) for p in range(3) for e in rt[p, layer]})
            sched.prepare_layer(layer)
            mapping = sched.ensure_experts(layer, need)
            page = layer * pages // 48
            assert all(page * page_slots <= s < (page + 1) * page_slots for s in mapping.values()), 'slot outside its page'
            assert len(set(mapping.values())) == len(need)
            sched.release_experts(); sched.finish_layer(layer)
            lru = sim[page]
            for e in need:
                k = (layer, e)
                if k not in lru:
                    sim_loads += 1
                    if len(lru) >= page_slots:
                        for victim in lru:
                            if victim[0] != layer: break
                        else: victim = next(iter(lru))
                        del lru[victim]
                    lru[k] = None
            for e in need: lru.move_to_end((layer, e))
        sched.end_pass()
        host = time.perf_counter() - t0
        occupancy = [0] * pages
        for key, slot in cache.resident.items():
            assert slot // page_slots == key[0] * pages // 48
            occupancy[slot // page_slots] += 1
        assert len(set(cache.resident.values())) == len(cache.resident) and max(occupancy) <= page_slots
        rows_out.append((cache.loads - l0, sim_loads - s0, host)); done += 1
        if done >= limit: break
    if done >= limit: break
torch.cuda.synchronize()
real = sum(r[0] for r in rows_out); simulated = sum(r[1] for r in rows_out)
steady = rows_out[6:]
out = dict(residency=residency.__file__, pages=pages, page_slots=page_slots, slots=cap, passes=done,
           runtime_loads=real, simulated_loads=simulated, relative_difference=(real - simulated) / simulated,
           host_ms_per_pass=1e3 * float(np.mean([r[2] for r in steady])), final_page_occupancy=occupancy,
           lifecycle_counts=cache.transfer_backend.lifecycle.snapshot()['counts'], invariants='slot-in-page, unique slots, page occupancy <= page size: held on every pass')
json.dump(out, open(sys.argv[1], 'w'), indent=1)
print(f"{pages}x{page_slots}={cap} slots | {done} passes | runtime loads {real} vs simulated {simulated} ({100*out['relative_difference']:+.2f}%) | host {out['host_ms_per_pass']:.1f} ms/pass | page occupancy {occupancy}")
