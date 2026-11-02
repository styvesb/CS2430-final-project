import numpy as np
from dataset_utils import evaluation_args, load_dataset, split_masks

args = evaluation_args("datasets/eagle3_expert_demand_v2.npz").parse_args()
d = load_dataset(args.dataset, strict_families=args.strict_families)
Y = d["Y"]
ids = d["request_ids"]

train, test = split_masks(d, args.split)
print("Evaluation split:", args.split)

# Frequency of each expert in training passes
frequency = Y[train].mean(axis=0)

labels = Y[test]
needed = labels.sum()

for k in [8, 16, 24, 32]:
    topk = np.argsort(frequency, axis=1)[:, -k:]

    predicted = np.zeros((48, 128), dtype=np.uint8)
    np.put_along_axis(predicted, topk, 1, axis=1)

    hits = (labels * predicted[None, :, :]).sum()

    print(f"Top-{k:2d} frequency recall: {hits/needed:.2%}")
