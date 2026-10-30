import numpy as np

d = np.load("datasets/eagle3_expert_demand_v2.npz")
Y = d["Y"]
ids = d["request_ids"]

requests = sorted(np.unique(ids))
train = np.isin(ids, requests[:9])
test = np.isin(ids, requests[9:])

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
