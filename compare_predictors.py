import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from dataset_utils import evaluation_args, load_dataset, split_masks

args = evaluation_args("datasets/eagle3_expert_demand_with_history.npz").parse_args()
d = load_dataset(args.dataset, strict_families=args.strict_families)

X_draft = d["X"].astype(np.float32).reshape(-1, 4096)
X_history = d["history"].astype(np.float32).reshape(-1, 6144)
Y = d["Y"].astype(np.float32)
ids = d["request_ids"]

train, test = split_masks(d, args.split)

print("Training:", train.sum(), args.split + ":", test.sum())

def evaluate(name, X):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[train])
    X_test = scaler.transform(X[test])

    model = Ridge(alpha=100.0, solver="lsqr")
    model.fit(X_train, Y[train].reshape(train.sum(), -1))

    scores = model.predict(X_test).reshape(-1, 48, 128)
    labels = Y[test]
    needed = labels.sum()

    results = []
    for k in [8, 16, 24, 32]:
        topk = np.argpartition(scores, -k, axis=2)[:, :, -k:]
        hits = np.take_along_axis(labels, topk, axis=2).sum()
        results.append(f"{hits / needed:.2%}")

    print(f"{name:18s} | " + " | ".join(results))

print(f"{'Model':18s} | Top-8  | Top-16 | Top-24 | Top-32")
print("-" * 65)

evaluate("Draft only", X_draft)
evaluate("History only", X_history)
evaluate(
    "Draft + History",
    np.concatenate([X_draft, X_history], axis=1)
)
