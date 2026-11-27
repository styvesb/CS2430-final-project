"""Check the runtime's enu_next eviction rule against an independent array reference.
Replays recorded validation routing through the real scheduler/cache with dummy 96-byte experts,
feeding it the next-pass head's scores computed from the recorded draft features, and compares loads
and resident sets after every pass. DEVICE=cuda uses the async CUDA backend, otherwise CPU/sync.
usage: script OUT.json SLOTS REQUESTS"""
import json, os, sys
cap, limit = int(sys.argv[2]), int(sys.argv[3])
os.environ.update(VPR_EVICTION_RULE='enu_next', VPR_EVICTION_DECAY='0.9', VPR_EXPERT_PAGE_SLOTS='0')
import numpy as np, torch
import residency
from residency.cache import TorchExpertStore, ExpertCache
from residency.scheduler import ResidencyScheduler, USE_RATE_PRIOR as PRIOR, USE_RATE_PRIOR_WEIGHT as WEIGHT
L, E = 48, 128; KEYS = L * E; LAYER_OF = np.repeat(np.arange(L), E); GAMMA = 0.9
B = '/home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z'
with np.load(B + '/step14_next_pass/next_pass_head.npz', allow_pickle=False) as d:
    mean, std, W, ybar = (d[k].astype(np.float32) for k in ('mean', 'std', 'W', 'ybar')); w = d['combiner'].astype(np.float64)
with np.load('experiments/vpr_merged_20261106_v1/eagle3_expert_demand_v3.npz', allow_pickle=False) as d:
    mask = np.flatnonzero(d['splits'] == 'validation'); prompts = d['prompt_ids'][mask]; passes = d['pass_indices'][mask]
    chosen = list(dict.fromkeys(prompts.tolist()))[:limit]; rows = np.flatnonzero(np.isin(prompts, chosen))
    routing = d['routing'][mask[rows]].astype(np.int64); X = d['X'][mask[rows]].astype(np.float32).reshape(len(rows), -1)
    prompts = prompts[rows]; passes = passes[rows]
scores_all = (((X - mean) / std) @ W + ybar).astype(np.float32)
order = []
for p in chosen:
    idx = np.flatnonzero(prompts == p); order.append(idx[np.argsort(passes[idx])])
a = torch.zeros((KEYS, 4, 8), dtype=torch.bfloat16); b = torch.zeros((KEYS, 8, 2), dtype=torch.bfloat16)
ASYNC = os.environ.get('DEVICE') == 'cuda'
if ASYNC: a = a.pin_memory(); b = b.pin_memory()
weights = {(l, e): (a[l * E + e], b[l * E + e]) for l in range(L) for e in range(E)}
store = TorchExpertStore(weights, cap * 96, device='cuda' if ASYNC else 'cpu', pin_memory=False)
cache = ExpertCache(store, transfer_backend=store.open_transfer_backend('async') if ASYNC else None)
sched = ResidencyScheduler(cache, layers=L, experts=E, predicted_per_layer=0)
assert sched.next_rule and store.capacity == cap
sched.next_combiner = w
sig = lambda z: 1.0 / (1.0 + np.exp(-z))
mismatches = 0; got_total = ref_total = npass = 0
for idx in order:
    if ASYNC: cache.drain_transfers(cold=True)
    else: cache.resident.clear(); cache.recency.clear(); cache.load_origin.clear(); cache.resident_mask[:] = False
    resident = np.zeros(KEYS, bool); cnt = np.zeros(KEYS); nexec = np.zeros(L); rate = np.full(KEYS, PRIOR); used_last = np.zeros(KEYS); occupied = 0
    for i in idx:
        rt = routing[i]; before = cache.loads; expected = 0; npass += 1
        s = scores_all[i].astype(np.float64)
        q0 = sig(w[0] + w[1] * s + w[3] * rate + w[4] * used_last)
        term = L * (1.0 - rate) * (1.0 + (1.0 - q0) / rate)
        sched.begin_pass(scores_all[i].reshape(L, E))
        for l in range(L):
            need = sorted({int(e) for p in range(3) for e in rt[p, l]})
            sched.prepare_layer(l); sched.ensure_experts(l, need); sched.release_experts(); sched.finish_layer(l)
            keys = l * E + np.array(need); blk = slice(l * E, (l + 1) * E)
            for k in keys[~resident[keys]]:
                expected += 1
                if occupied == cap:
                    m = resident.copy(); m[keys] = False
                    dist = np.where(np.arange(L) > l, np.arange(L) - l, L - (l - np.arange(L)))[LAYER_OF].astype(np.float64)
                    score = dist + term
                    score[blk] = L + L * (1.0 - q0[blk]) / rate[blk]
                    victim = int(np.where(m, score, -np.inf).argmax())
                    resident[victim] = False; occupied -= 1
                resident[k] = True; occupied += 1
            used = np.zeros(E); used[need] = 1.0
            count = GAMMA * cnt[blk] + used; runs = GAMMA * nexec[l] + 1
            new = (count + WEIGHT * PRIOR) / (runs + WEIGHT)
            q = sig(w[0] + w[1] * s[blk] + w[2] * used + w[3] * rate[blk] + w[4] * used_last[blk])
            term[blk] = L * (1.0 - q) / new
            cnt[blk] = count; nexec[l] = runs; rate[blk] = new; used_last[blk] = used
        sched.end_pass()
        got = cache.loads - before; got_total += got; ref_total += expected
        mismatches += (got != expected) or ({k[0] * E + k[1] for k in cache.resident} != set(np.flatnonzero(resident).tolist()))
out = dict(residency=residency.__file__, backend='async-cuda' if ASYNC else 'cpu-sync', slots=cap, requests=len(order), passes=npass,
           runtime_loads=got_total, reference_loads=ref_total, mismatching_passes=int(mismatches), loads_per_pass=got_total / npass)
json.dump(out, open(sys.argv[1], 'w'), indent=1); print(out)
