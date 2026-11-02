import json
from pathlib import Path
import time

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from dataset_utils import evaluation_args, load_dataset, split_masks

parser = evaluation_args("datasets/eagle3_expert_demand_with_history.npz")
parser.add_argument("--predictor", choices=["all", "draft", "history", "combined"], default="all")
parser.add_argument("--alpha", type=float, default=100.0)
parser.add_argument("--output", type=Path, help="Write full-precision metrics to a new JSON file")
args = parser.parse_args()
if not np.isfinite(args.alpha) or args.alpha <= 0:
    parser.error("--alpha must be finite and positive")
if args.output is not None and args.output.exists():
    raise FileExistsError(f"Refusing to overwrite results: {args.output}")
d = load_dataset(args.dataset, strict_families=args.strict_families)

X_draft = (d["X"].astype(np.float32).reshape(-1, 4096)
           if args.predictor in {"all", "draft", "combined"} else None)
X_history = (d["history"].astype(np.float32).reshape(-1, 6144)
             if args.predictor in {"all", "history", "combined"} else None)
Y = d["Y"].astype(np.float32)
ids = d["request_ids"]

train, test = split_masks(d, args.split)

print("Training:", train.sum(), args.split + ":", test.sum())

def evaluate(name, X):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[train])
    X_test = scaler.transform(X[test])

    model = Ridge(alpha=args.alpha, solver="cholesky")
    fit_start = time.perf_counter()
    model.fit(X_train, Y[train].reshape(train.sum(), -1))
    fit_seconds = time.perf_counter() - fit_start
    print(f"{name} fit time (seconds): {fit_seconds:.3f}")

    scores = model.predict(X_test).reshape(-1, 48, 128)
    labels = Y[test]
    needed = labels.sum()
    layer_needed = labels.sum(axis=(0, 2), dtype=np.int64)

    results = []
    recalls, hit_counts = {}, {}
    layer_recalls, layer_hit_counts, macro_recalls = {}, {}, {}
    for k in [8, 16, 24, 32]:
        topk = np.argpartition(scores, -k, axis=2)[:, :, -k:]
        matched = np.take_along_axis(labels, topk, axis=2)
        hits = matched.sum()
        layer_hits = matched.sum(axis=(0, 2), dtype=np.int64)
        layer_recall = layer_hits / layer_needed
        layer_recalls[str(k)] = layer_recall.tolist()
        layer_hit_counts[str(k)] = layer_hits.tolist()
        macro_recalls[str(k)] = float(layer_recall.mean())
        hit_counts[str(k)] = int(hits)
        recalls[str(k)] = float(hits / needed)
        results.append(f"{hits / needed:.2%}")

    print(f"{name:18s} | " + " | ".join(results))
    return {"name": name, "alpha": args.alpha, "fit_seconds": fit_seconds,
            "recall": recalls, "hits": hit_counts, "needed": int(needed),
            "per_layer_recall": layer_recalls, "per_layer_hits": layer_hit_counts,
            "per_layer_needed": layer_needed.tolist(), "macro_recall": macro_recalls}

print(f"{'Model':18s} | Top-8  | Top-16 | Top-24 | Top-32")
print("-" * 65)

evaluations = []
if args.predictor in {"all", "draft"}:
    evaluations.append(evaluate("Draft only", X_draft))
if args.predictor in {"all", "history"}:
    evaluations.append(evaluate("History only", X_history))
if args.predictor in {"all", "combined"}:
    X_combined = np.concatenate([X_draft, X_history], axis=1)
    del X_draft, X_history
    evaluations.append(evaluate("Draft + History", X_combined))

if args.output is not None:
    with args.output.open("x") as output:
        json.dump({"dataset": str(args.dataset), "split": args.split,
                   "solver": "cholesky", "fit_intercept": True,
                   "standardization": "train-only StandardScaler", "dtype": "float32",
                   "train_passes": int(train.sum()), "evaluation_passes": int(test.sum()),
                   "workload_sha256": str(d["workload_sha256"]),
                   "evaluations": evaluations}, output, indent=2)
        output.write("\n")
