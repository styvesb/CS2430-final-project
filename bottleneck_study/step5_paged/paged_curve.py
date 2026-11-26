"""CPU-only: expert loads per pass for a slot pool split into per-layer-range pages.

A page is an independent LRU cache of `page_slots` slots serving a contiguous range of
layers (layer l -> page l*P//48). P=1 is the existing single global pool. Demand-only,
cold at request start, same grouping rule as the runtime. Two workloads:
  validation : recorded verification passes from the merged dataset (prefill not recorded)
  benchmark  : the recorded verification passes of the step4 benchmark prompts
"""
import json, sys, glob, os, time
from collections import OrderedDict
import numpy as np

LAYERS = 48
CONFIGS = [(1, 64), (1, 768), (1, 992), (2, 992), (3, 992), (4, 800), (4, 992), (6, 512), (1, 1984), (1, 2976)]

def simulate(requests, pages, page_slots):
    """requests: list of list of passes; pass = [layer][position] -> iterable of expert ids."""
    loads = uses = npass = 0
    per_request = []
    for req in requests:
        lrus = [OrderedDict() for _ in range(pages)]
        before = loads
        for rt in req:
            npass += 1
            for layer in range(LAYERS):
                lru = lrus[layer * pages // LAYERS]
                rows = [set((layer << 7) | int(e) for e in row) for row in rt[layer]]
                start = 0
                while start < len(rows):
                    need = set(); end = start
                    while end < len(rows) and len(need | rows[end]) <= page_slots:
                        need |= rows[end]; end += 1
                    for k in need:
                        uses += 1
                        if k in lru: continue
                        loads += 1
                        if len(lru) >= page_slots:
                            for victim in lru:
                                if victim not in need: break
                            del lru[victim]
                        lru[k] = None
                    for k in need: lru.move_to_end(k)
                    start = end
        per_request.append(loads - before)
    return loads, uses, npass, per_request

def validation_requests():
    with np.load('experiments/vpr_merged_20261106_v1/eagle3_expert_demand_v3.npz', allow_pickle=False) as d:
        mask = d['splits'] == 'validation'
        routing = d['routing'][mask].astype(np.int32)      # (N, 3 positions, 48 layers, 8)
        prompts = d['prompt_ids'][mask]; passes = d['pass_indices'][mask]
    out = []
    for p in dict.fromkeys(prompts.tolist()):
        idx = np.flatnonzero(prompts == p); idx = idx[np.argsort(passes[idx])]
        out.append([routing[i].transpose(1, 0, 2).tolist() for i in idx])   # -> [layer][position][8]
    return out

def benchmark_requests(root):
    names, out = [], []
    for f in sorted(glob.glob(os.path.join(root, '*.jsonl'))):
        lines = [json.loads(l) for l in open(f)]
        out.append([l['routing'] for l in lines[1:]]); names.append(os.path.basename(f)[:-6])
    return names, out

result = {}
workloads = {'validation': (None, validation_requests())}
for tok in (24, 96):
    n, r = benchmark_requests(f'{sys.argv[2]}/oracle_references/tokens{tok}')
    workloads[f'benchmark{tok}'] = (n, r)
for name, (names, reqs) in workloads.items():
    result[name] = []
    for pages, slots in CONFIGS:
        t0 = time.time()
        loads, uses, npass, per = simulate(reqs, pages, slots)
        row = dict(pages=pages, page_slots=slots, total_slots=pages * slots, gpu_GiB=pages * slots * 9 / 1024,
                   requests=len(reqs), passes=npass, loads_per_pass=loads / npass, miss_ratio=loads / uses,
                   mean_loads_per_request=loads / len(reqs))
        if names: row['per_request'] = dict(zip(names, per))
        result[name].append(row)
        print(f"{name:12s} {pages}x{slots:<5d}={pages*slots:5d} slots {row['gpu_GiB']:5.1f} GiB  loads/pass {row['loads_per_pass']:7.1f}  miss {row['miss_ratio']:.3f}  loads/request {row['mean_loads_per_request']:8.0f}  passes/request {npass/len(reqs):5.1f}  {time.time()-t0:4.0f}s", flush=True)
json.dump(result, open(sys.argv[1], 'w'), indent=1)
