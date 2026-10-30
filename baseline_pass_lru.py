import numpy as np

R = np.load("datasets/eagle3_expert_demand_smoke.npz")["routing"]

for capacity in [8, 16, 24, 32, 48]:
    caches = [[] for _ in range(48)]
    hits = 0
    total = 0

    for step in R:
        for layer in range(48):
            # Unique experts required during this verification pass
            needed = set(map(int, step[:, layer, :].flatten()))

            cache = caches[layer]

            # Evaluate residency BEFORE processing the pass
            hits += len(needed.intersection(cache))
            total += len(needed)

            # Update LRU AFTER the pass
            # All experts used in the pass receive the same recency.
            # Sorted order provides deterministic tie-breaking.
            for expert in sorted(needed):
                if expert in cache:
                    cache.remove(expert)
                elif len(cache) >= capacity:
                    cache.pop(0)
                cache.append(expert)

    print(
        f"Capacity {capacity:2d}: "
        f"pre-pass recall = {hits/total:.2%}"
    )
