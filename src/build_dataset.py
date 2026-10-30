from pathlib import Path
import numpy as np

drafts = sorted(Path("draft_traces").glob("*.npz"))
routes = sorted(Path("raw_routing").glob("*.npz"))

X, Y, R = [], [], []

for i in range(min(len(drafts), len(routes) - 1)):
    with np.load(drafts[i]) as d:
        features = d["features"][0]
        draft_tokens = d["draft_tokens"][0]

    with np.load(routes[i + 1]) as r:
        routing = r["routing"]
        target_tokens = r["input_ids"]

    assert np.array_equal(draft_tokens, target_tokens[1:3])
    assert features.shape == (2, 2048)
    assert routing.shape == (3, 48, 8)
    assert np.all((routing >= 0) & (routing < 128))

    labels = np.zeros((48, 128), dtype=np.uint8)

    for layer in range(48):
        experts = np.unique(routing[:, layer, :])
        labels[layer, experts] = 1

    X.append(features.astype(np.float16))
    Y.append(labels)
    R.append(routing.astype(np.uint8))

X = np.stack(X)
Y = np.stack(Y)
R = np.stack(R)

Path("datasets").mkdir(exist_ok=True)

np.savez_compressed(
    "datasets/eagle3_expert_demand_smoke.npz",
    X=X,
    Y=Y,
    routing=R,
)

print("X:", X.shape)
print("Y:", Y.shape)
print("Routing:", R.shape)
print("Average experts needed per layer:", Y.sum(axis=2).mean())
print("Dataset saved successfully.")
