import numpy as np

d = np.load("datasets/eagle3_expert_demand_v2.npz")
Y = d["Y"]
ids = d["request_ids"]

requests = sorted(np.unique(ids))
test_ids = requests[9:]

print("Held-out requests:", test_ids)

for capacity in [8, 16, 24, 32]:
    hits = 0
    total = 0

    for request_id in test_ids:
        caches = [[] for _ in range(48)]

        for step in Y[ids == request_id]:
            for layer in range(48):
                needed = set(np.flatnonzero(step[layer]).tolist())
                cache = caches[layer]

                hits += len(needed.intersection(cache))
                total += len(needed)

                for expert in sorted(needed):
                    if expert in cache:
                        cache.remove(expert)
                    elif len(cache) >= capacity:
                        cache.pop(0)
                    cache.append(expert)

    print(
        f"Capacity {capacity:2d}: "
        f"LRU recall = {hits / total:.2%}"
    )
