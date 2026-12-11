"""Offline Belady (farthest-next-use) load-count lower bound on the replay traces. CPU only.

Per request the cache starts cold. Access steps are (pass, layer); each needs the union of the pass's routed experts at
that layer (the replay's token groups are a single group per layer when capacity >= 24). Belady with demand loading gives
the minimum number of loads ANY policy needs at this capacity (a prefetch is also a load), so it bounds every policy's
loads from below. Modeled time uses the same fitted cost model as replay (768 slots: coefficients extrapolated from 64).

  .venv/bin/python -m baselines.policy.belady_bound --capacity 768 --split validation
"""
import argparse, heapq, json
from collections import defaultdict
import numpy as np
from baselines.spice.evaluate import DATASET, evaluation_rows
from baselines.spice.simulate import COST_MODEL_MS
from dataset_utils import load_dataset, split_masks

INF = 1 << 60


def belady_loads(steps, capacity):
    """steps: list of sets of keys needed together. Returns the minimum number of loads from a cold cache."""
    nxt = defaultdict(list)
    for t, keys in enumerate(steps):
        for k in keys:
            nxt[k].append(t)
    pos = defaultdict(int)
    resident, heap, loads = {}, [], 0
    for t, keys in enumerate(steps):
        for k in keys:
            pos[k] += 1                                  # now points past the current use
        for k in keys:
            if k not in resident:
                loads += 1
                held = []
                while len(resident) >= capacity:
                    neg, victim = heapq.heappop(heap)
                    if victim not in resident or resident[victim] != -neg:
                        continue                                  # stale entry
                    if victim in keys:
                        held.append((neg, victim)); continue      # needed by this step: not evictable
                    del resident[victim]
                for item in held:
                    heapq.heappush(heap, item)
            n = nxt[k][pos[k]] if pos[k] < len(nxt[k]) else INF
            resident[k] = n
            heapq.heappush(heap, (-n, k))
    return loads


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--capacity', type=int, required=True)
    p.add_argument('--split', default='validation')
    p.add_argument('--out', default=None)
    a = p.parse_args()
    data = load_dataset(DATASET)
    _, ev = split_masks(data, a.split)
    rows, segments = evaluation_rows(data, ev, 0)
    routing = data['routing'][rows]
    per = []
    for seg in segments:
        steps = []
        for r in seg:
            for layer in range(routing.shape[2]):
                steps.append({(layer, int(e)) for e in np.unique(routing[r, :, layer])})
        assert max(map(len, steps)) <= a.capacity
        per.append((belady_loads(steps, a.capacity), len(seg)))
    loads = sum(x for x, _ in per); passes = sum(n for _, n in per)
    miss, pre = COST_MODEL_MS.get(a.capacity, COST_MODEL_MS[64])
    res = dict(capacity=a.capacity, split=a.split, requests=len(per), passes=passes, belady_loads=loads,
               loads_per_pass=loads / passes, per_request=per,
               model_ms_if_all_demand=loads * miss, model_ms_if_all_hidden_prefetch=loads * pre)
    print({k: v for k, v in res.items() if k != 'per_request'})
    if a.out:
        json.dump(res, open(a.out, 'w'))


if __name__ == '__main__':
    main()
