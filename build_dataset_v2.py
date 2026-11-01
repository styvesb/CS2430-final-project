from pathlib import Path
import argparse
import numpy as np

def load_records(directory, prefix):
    records = {}

    for path in Path(directory).glob("*.npz"):
        if len(path.stem.removeprefix(prefix)) != 32:
            continue

        with np.load(path) as d:
            ids = d["request_ids"]
            positions = d["token_starts"]

            # Current smoke test: one request per trace.
            assert len(ids) == len(positions) == 1

            key = (str(ids[0]), int(positions[0]))
            assert key not in records, f"Duplicate key: {key}"

            records[key] = {
                k: d[k].copy() for k in d.files
            }

    return records

parser = argparse.ArgumentParser()
parser.add_argument(
    "--run-dir",
    type=Path,
    default=None,
    help="Experiment directory containing draft_traces/ and raw_routing/",
)
args = parser.parse_args()

run_dir = args.run_dir
draft_dir = run_dir / "draft_traces" if run_dir else Path("draft_traces")
route_dir = run_dir / "raw_routing" if run_dir else Path("raw_routing")
output_path = (
    run_dir / "eagle3_expert_demand_v2.npz"
    if run_dir
    else Path("datasets/eagle3_expert_demand_v2.npz")
)

drafts = load_records(draft_dir, "draft_")
routes = load_records(route_dir, "step_")

X, Y, R, request_ids = [], [], [], []
matched = 0
skipped = 0

for key in sorted(drafts):
    request_id, position = key

    # Find the next target execution for this request.
    candidates = [
        k for k in routes
        if k[0] == request_id and k[1] > position
    ]

    if not candidates:
        skipped += 1
        continue

    next_key = min(candidates, key=lambda k: k[1])

    d = drafts[key]
    r = routes[next_key]

    features = d["features"][0]
    draft_tokens = d["draft_tokens"][0]
    routing = r["routing"]
    target_tokens = r["input_ids"]

    if routing.shape[0] != 3:
        skipped += 1
        continue

    assert np.array_equal(
        draft_tokens, target_tokens[1:3]
    ), f"Token mismatch: {key} -> {next_key}"

    assert features.shape == (2, 2048)
    assert routing.shape == (3, 48, 8)
    assert np.all((routing >= 0) & (routing < 128))

    labels = np.zeros((48, 128), dtype=np.uint8)
    for layer in range(48):
        labels[layer, np.unique(routing[:, layer, :])] = 1

    X.append(features.astype(np.float16))
    Y.append(labels)
    R.append(routing.astype(np.uint8))
    request_ids.append(request_id)
    matched += 1

assert matched > 0, "No matching verification passes found"

output_path.parent.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    output_path,
    X=np.stack(X),
    Y=np.stack(Y),
    routing=np.stack(R),
    request_ids=np.asarray(request_ids),
)

print("Draft traces:", len(drafts))
print("Target traces:", len(routes))
print("Matched verification passes:", matched)
print("Skipped:", skipped)
print("X shape:", np.stack(X).shape)
print("Y shape:", np.stack(Y).shape)
