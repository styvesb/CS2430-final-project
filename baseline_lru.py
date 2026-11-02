import numpy as np
from dataset_utils import evaluation_args, load_dataset, request_segments, split_masks

args = evaluation_args("datasets/eagle3_expert_demand_v2.npz").parse_args()
d = load_dataset(args.dataset, strict_families=args.strict_families)
R = d["routing"]
_, test = split_masks(d, args.split, need_train=False)

for capacity in [8, 16, 24, 32, 48]:
    hits = 0
    accesses = 0

    for indices in request_segments(d, test):
        caches = [[] for _ in range(48)]
        for step in R[indices]:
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
