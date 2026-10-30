import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

d = np.load("datasets/eagle3_expert_demand_with_history.npz")

X_draft = d["X"].astype(np.float32).reshape(-1, 4096)
X_history = d["history"].astype(np.float32).reshape(-1, 6144)
X = np.concatenate([X_draft, X_history], axis=1)

Y = d["Y"].astype(np.float32)
ids = d["request_ids"]

requests = sorted(np.unique(ids))
train = np.isin(ids, requests[:9])
test = np.isin(ids, requests[9:])

scaler = StandardScaler()
X_train = scaler.fit_transform(X[train])
X_test = scaler.transform(X[test])

model = Ridge(alpha=100.0, solver="lsqr")
model.fit(X_train, Y[train].reshape(train.sum(), -1))

scores = model.predict(X_test).reshape(-1, 48, 128)

np.savez_compressed(
    "datasets/combined_predictions_test.npz",
    scores=scores.astype(np.float32),
    labels=Y[test].astype(np.uint8),
    routing=d["routing"][test],
    request_ids=ids[test],
)

print("Saved predictions:", scores.shape)
print("Test requests:", np.unique(ids[test]))
