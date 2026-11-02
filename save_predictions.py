import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from pathlib import Path
from dataset_utils import evaluation_args, load_dataset, metadata_subset, save_npz, split_masks

parser = evaluation_args("datasets/eagle3_expert_demand_with_history.npz")
parser.add_argument("--output", type=Path)
args = parser.parse_args()
destination = args.output or Path(f"datasets/combined_predictions_{args.split}.npz")
if destination.exists():
    raise FileExistsError(f"Refusing to overwrite predictions: {destination}")
d = load_dataset(args.dataset, strict_families=args.strict_families)

X_draft = d["X"].astype(np.float32).reshape(-1, 4096)
X_history = d["history"].astype(np.float32).reshape(-1, 6144)
X = np.concatenate([X_draft, X_history], axis=1)

Y = d["Y"].astype(np.float32)
ids = d["request_ids"]

train, test = split_masks(d, args.split)

scaler = StandardScaler()
X_train = scaler.fit_transform(X[train])
X_test = scaler.transform(X[test])

model = Ridge(alpha=100.0, solver="lsqr")
model.fit(X_train, Y[train].reshape(train.sum(), -1))

scores = model.predict(X_test).reshape(-1, 48, 128)

save_npz(
    destination,
    scores=scores.astype(np.float32),
    labels=Y[test].astype(np.uint8),
    routing=d["routing"][test],
    **metadata_subset(d, test),
)

print("Saved predictions:", scores.shape)
print("Evaluation split:", args.split, "Requests:", np.unique(ids[test]))
