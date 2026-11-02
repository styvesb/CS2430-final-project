import numpy as np
from dataset_utils import evaluation_args, load_dataset, request_segments, split_masks

args = evaluation_args("datasets/eagle3_expert_demand_v2.npz").parse_args()
d = load_dataset(args.dataset, strict_families=args.strict_families)
Y = d["Y"]
ids = d["request_ids"]

_, test = split_masks(d, args.split, need_train=False)

print("Evaluation split:", args.split, "Held-out prompts:", np.unique(d["prompt_ids"][test]))

for capacity in [8, 16, 24, 32]:
    hits = 0
    total = 0

    for indices in request_segments(d, test):
        caches = [[] for _ in range(48)]

        for step in Y[indices]:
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
