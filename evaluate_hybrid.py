import numpy as np
from dataset_utils import evaluation_args, load_dataset, request_segments, split_masks

args = evaluation_args("datasets/combined_predictions_validation.npz").parse_args()
d = load_dataset(args.dataset, strict_families=args.strict_families)
_, test = split_masks(d, args.split, need_train=False)
print("Evaluation split:", args.split)

scores = d["scores"]
labels = d["labels"]
ids = d["request_ids"]

def evaluate(capacity, replacements):
    hits = 0
    total = 0

    for indices in request_segments(d, test):
        caches = [[] for _ in range(48)]

        for i in indices:
            for layer in range(48):
                cache = caches[layer]
                prediction = scores[i, layer]

                # Start with the current LRU cache.
                resident = set(cache)

                # Replace up to 'replacements' experts before verification.
                # Only swap when a nonresident has a higher predicted score.
                for _ in range(min(replacements, len(resident))):
                    if not resident:
                        break

                    victim = min(resident, key=lambda e: prediction[e])
                    candidates = [
                        e for e in range(128)
                        if e not in resident
                    ]
                    incoming = max(candidates, key=lambda e: prediction[e])

                    if prediction[incoming] <= prediction[victim]:
                        break

                    resident.remove(victim)
                    resident.add(incoming)

                needed = set(np.flatnonzero(labels[i, layer]))
                hits += len(resident & needed)
                total += len(needed)

                # Update the actual cache state using LRU order,
                # with the prediction-adjusted residency as starting state.
                cache = [e for e in cache if e in resident]
                cache += sorted(resident - set(cache))

                for expert in sorted(needed):
                    if expert in cache:
                        cache.remove(expert)
                    elif len(cache) >= capacity:
                        cache.pop(0)
                    cache.append(expert)

                caches[layer] = cache

    return hits / total

print("Capacity | LRU | Hybrid-2 | Hybrid-4 | Hybrid-8")
print("-" * 55)

for capacity in [8, 16, 24, 32]:
    results = [evaluate(capacity, r) for r in [0, 2, 4, 8]]
    print(
        f"{capacity:8d} | " +
        " | ".join(f"{v:.2%}" for v in results)
    )
