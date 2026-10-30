import numpy as np

R = np.load("datasets/eagle3_expert_demand_smoke.npz")["routing"]

for capacity in [8, 16, 24, 32, 48]:
    caches = [[] for _ in range(48)]
    hits = 0
    accesses = 0

    for step in R:
        for layer in range(48):
            for token in range(3):
                for expert in step[token, layer]:
                    expert = int(expert)
                    accesses += 1

                    cache = caches[layer]

                    if expert in cache:
                        hits += 1
                        cache.remove(expert)
                    elif len(cache) >= capacity:
                        cache.pop(0)

                    cache.append(expert)

    print(
        f"Capacity {capacity:2d}: "
        f"hit rate = {hits/accesses:.2%}"
    )
