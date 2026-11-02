import numpy as np
from dataset_utils import evaluation_args, load_dataset, request_segments, split_masks

args = evaluation_args("datasets/eagle3_expert_demand_v2.npz").parse_args()
d = load_dataset(args.dataset, strict_families=args.strict_families)
R = d["routing"]
_, test = split_masks(d, args.split, need_train=False)

for capacity in [8, 16, 24, 32, 48]:
    hits = 0
    total = 0

    for indices in request_segments(d, test):
        caches = [[] for _ in range(48)]
        for step in R[indices]:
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
