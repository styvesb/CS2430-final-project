import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

d = np.load("datasets/eagle3_expert_demand_v2.npz")

X = d["X"].astype(np.float32).reshape(-1, 4096)
Y = d["Y"].astype(np.float32)
ids = d["request_ids"]

requests = sorted(np.unique(ids))
train_ids = requests[:9]
test_ids = requests[9:]

train = np.isin(ids, train_ids)
test = np.isin(ids, test_ids)

print("Training examples:", train.sum())
print("Test examples:", test.sum())
print("Held-out requests:", test_ids)

scaler = StandardScaler()
X_train = scaler.fit_transform(X[train])
X_test = scaler.transform(X[test])

model = Ridge(alpha=100.0, solver="lsqr")
model.fit(X_train, Y[train].reshape(train.sum(), -1))

scores = model.predict(X_test).reshape(-1, 48, 128)
labels = Y[test]

for k in [8, 16, 24, 32]:
    topk = np.argpartition(scores, -k, axis=2)[:, :, -k:]

    predicted = np.zeros_like(labels)
    np.put_along_axis(predicted, topk, 1, axis=2)

    hits = (predicted * labels).sum()
    needed = labels.sum()

    print(f"Top-{k:2d} expert recall: {hits / needed:.2%}")
