"""Check the runtime's expected-next-use eviction against an independent array simulation.
CPU only (CPU store, synchronous loads, 96-byte dummy experts): replays recorded validation routing
through the real scheduler/cache with VPR_EVICTION_RULE=enu and compares loads pass by pass.
usage: script OUT.json SLOTS GAMMA REQUESTS"""
import json, os, sys
cap, gamma, limit = int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
os.environ.update(VPR_EVICTION_RULE='enu', VPR_EVICTION_DECAY=str(gamma), VPR_EXPERT_PAGE_SLOTS='0')
import numpy as np, torch
import residency
from residency.cache import TorchExpertStore, ExpertCache
from residency.scheduler import ResidencyScheduler, USE_RATE_PRIOR as PRIOR, USE_RATE_PRIOR_WEIGHT as WEIGHT
L, E = 48, 128; KEYS = L * E; LAYER_OF = np.repeat(np.arange(L), E)
with np.load(os.environ.get('RANKINGS', 'head_rankings_val_test.npz'), allow_pickle=False) as d:
    mask = d['splits'] == 'validation'
    routing = d['routing'][mask].astype(np.int64); prompts = d['prompt_ids'][mask]; passes = d['pass_indices'][mask]
order = []
for p in list(dict.fromkeys(prompts.tolist()))[:limit]:
    idx = np.flatnonzero(prompts == p); order.append(idx[np.argsort(passes[idx])])
a = torch.zeros((KEYS, 4, 8), dtype=torch.bfloat16); b = torch.zeros((KEYS, 8, 2), dtype=torch.bfloat16)
weights = {(l, e): (a[l * E + e], b[l * E + e]) for l in range(L) for e in range(E)}
ASYNC = os.environ.get('DEVICE') == 'cuda'     # optional: same check through the async CUDA backend
if ASYNC:
    a = a.pin_memory(); b = b.pin_memory(); weights = {(l, e): (a[l * E + e], b[l * E + e]) for l in range(L) for e in range(E)}
store = TorchExpertStore(weights, cap * 96, device='cuda' if ASYNC else 'cpu', pin_memory=False)
cache = ExpertCache(store, transfer_backend=store.open_transfer_backend('async') if ASYNC else None); sched = ResidencyScheduler(cache, layers=L, experts=E, predicted_per_layer=0)
assert sched.eviction_rule == 'enu' and store.capacity == cap
mismatches = 0; rows = []
for idx in order:
    if ASYNC: cache.drain_transfers(cold=True)
    else: cache.resident.clear(); cache.recency.clear(); cache.load_origin.clear(); cache.resident_mask[:] = False   # cold request
    resident = np.zeros(KEYS, bool); cnt = np.zeros(KEYS); nexec = np.zeros(L); occupied = 0
    for i in idx:
        rt = routing[i]; before = cache.loads; expected = 0
        sched.begin_pass(None)
        for l in range(L):
            need = sorted({int(e) for p in range(3) for e in rt[p, l]})
            sched.prepare_layer(l); sched.ensure_experts(l, need); sched.release_experts(); sched.finish_layer(l)
            keys = l * E + np.array(need)
            for k in keys[~resident[keys]]:
                expected += 1
                if occupied == cap:
                    m = resident.copy(); m[keys] = False
                    p = (cnt + WEIGHT * PRIOR) / (nexec[LAYER_OF] + WEIGHT)
                    dist = np.where(np.arange(L) > l, np.arange(L) - l, L - (l - np.arange(L)))[LAYER_OF]
                    victim = int(np.where(m, dist + L * (1.0 / p - 1.0), -np.inf).argmax())
                    resident[victim] = False; occupied -= 1
                resident[k] = True; occupied += 1
            want = np.zeros(E); want[need] = 1
            cnt[l * E:(l + 1) * E] = gamma * cnt[l * E:(l + 1) * E] + want; nexec[l] = gamma * nexec[l] + 1
        sched.end_pass()
        got = cache.loads - before; rows.append((got, expected)); mismatches += got != expected
        same = {k[0] * E + k[1] for k in cache.resident} == set(np.flatnonzero(resident).tolist())
        mismatches += not same
out = dict(residency=residency.__file__, slots=cap, gamma=gamma, requests=len(order), passes=len(rows),
           runtime_loads=sum(r[0] for r in rows), simulated_loads=sum(r[1] for r in rows), mismatching_passes=int(mismatches),
           loads_per_pass=sum(r[0] for r in rows) / len(rows))
json.dump(out, open(sys.argv[1], 'w'), indent=1); print(out)
