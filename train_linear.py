import time

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from dataset_utils import evaluation_args, load_dataset, split_masks

args = evaluation_args("datasets/eagle3_expert_demand_v2.npz").parse_args()
d = load_dataset(args.dataset, strict_families=args.strict_families)

X = d["X"].astype(np.float32).reshape(-1, 4096)
Y = d["Y"].astype(np.float32)
ids = d["request_ids"]

train, test = split_masks(d, args.split)

print("Training examples:", train.sum())
print(args.split.capitalize() + " examples:", test.sum())
print("Evaluation split:", args.split, "Held-out prompts:", np.unique(d["prompt_ids"][test]))

scaler = StandardScaler()
X_train = scaler.fit_transform(X[train])
X_test = scaler.transform(X[test])

model = Ridge(alpha=100.0, solver="cholesky")
fit_start = time.perf_counter()
model.fit(X_train, Y[train].reshape(train.sum(), -1))
print(f"Ridge fit time (seconds): {time.perf_counter() - fit_start:.3f}")

scores = model.predict(X_test).reshape(-1, 48, 128)
labels = Y[test]

for k in [8, 16, 24, 32]:
    topk = np.argpartition(scores, -k, axis=2)[:, :, -k:]

    predicted = np.zeros_like(labels)
    np.put_along_axis(predicted, topk, 1, axis=2)

    hits = (predicted * labels).sum()
    needed = labels.sum()

    print(f"Top-{k:2d} expert recall: {hits / needed:.2%}")
