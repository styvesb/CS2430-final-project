import numpy as np

source = "datasets/eagle3_expert_demand_v2.npz"
destination = "datasets/eagle3_expert_demand_with_history.npz"

with np.load(source) as d:
    X = d["X"]
    Y = d["Y"]
    routing = d["routing"]
    request_ids = d["request_ids"]

history = np.zeros_like(Y)

for i in range(1, len(Y)):
    if request_ids[i] == request_ids[i - 1]:
        history[i] = Y[i - 1]

np.savez_compressed(
    destination,
    X=X,
    Y=Y,
    routing=routing,
    request_ids=request_ids,
    history=history,
)

print("Saved:", destination)
print("History shape:", history.shape)
print("First pass of each request has zero history.")
