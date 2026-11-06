"""Shared metadata checks for the existing offline dataset/evaluation scripts."""

import argparse
from collections import defaultdict
import hashlib
import os
from pathlib import Path
import uuid
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parent
WORKLOAD = ROOT / "prompts/workload_v2.jsonl"
# Explicitly registered extension: original 500 plus the 1,113 sealed overnight
# completions, in frozen workload order. Never accept arbitrary embedded rows.
VPR_MERGED_WORKLOAD_SHA256 = "84a11a010185ed5b4eaa01dd1d69e52380d5ce560d67fd204328986058dc14cc"
ROW_METADATA = ("prompt_ids", "splits", "request_ids", "run_ids", "attempt_ids",
                "categories", "topic_families", "family_kinds", "pass_indices",
                "draft_positions", "target_positions")


def frozen_rows():
    import json
    return [json.loads(line) for line in WORKLOAD.read_text().splitlines()]


def dataset_rows(data):
    import json
    recorded = str(data.get("workload_sha256", ""))
    if recorded == hashlib.sha256(WORKLOAD.read_bytes()).hexdigest():
        return frozen_rows()
    if recorded != VPR_MERGED_WORKLOAD_SHA256:
        raise ValueError("Missing/different frozen workload hash; rebuild the manifest-aware dataset")
    text = str(data.get("workload_rows_json", ""))
    if hashlib.sha256(text.encode()).hexdigest() != recorded:
        raise ValueError("Versioned workload rows/hash mismatch")
    rows = [json.loads(line) for line in text.splitlines()]
    original = frozen_rows()
    if rows[:len(original)] != original or any(r["split"] != "train" for r in rows[len(original):]):
        raise ValueError("Versioned workload must preserve original rows and add training only")
    return rows


def validate_metadata(data, rows=None, *, strict_families=False):
    """Fail on known leakage or ambiguous ordering; retain unresolved-family warnings."""
    # Metadata-only callers (e.g. the original frozen Ridge exporter) retain
    # their v2 default. Full datasets must pass dataset_rows() in load_dataset.
    rows = (dataset_rows(data) if "workload_sha256" in data else frozen_rows()) if rows is None else rows
    expected = {r["id"]: r for r in rows}
    for key in ROW_METADATA:
        if key not in data:
            raise ValueError(f"Missing {key}; rebuild from collection manifests (no request-ID split fallback)")
    n = len(data["prompt_ids"])
    if n == 0 or any(data[k].shape != (n,) for k in ROW_METADATA):
        raise ValueError("Empty dataset or inconsistent metadata shapes")
    if not set(data["splits"].tolist()) <= {"train", "validation", "test"}:
        raise ValueError("Unknown split")
    for key in ("pass_indices", "draft_positions", "target_positions"):
        if not np.issubdtype(data[key].dtype, np.integer) or (data[key] < 0).any():
            raise ValueError(f"Invalid {key}")
    if not (data["target_positions"] > data["draft_positions"]).all():
        raise ValueError("Draft must precede target verification")
    groups, request_owner = {}, {}
    fields = {"splits": "split", "categories": "category", "topic_families": "topic_family",
              "family_kinds": "family_kind"}
    families = defaultdict(set)
    for i, prompt_id in enumerate(data["prompt_ids"].tolist()):
        if prompt_id not in expected:
            raise ValueError(f"Unknown prompt ID: {prompt_id}")
        row = expected[prompt_id]
        for field, original in fields.items():
            if data[field][i] != row[original]:
                raise ValueError(f"Frozen workload {field} mismatch for {prompt_id}")
        identity = tuple(str(data[k][i]) for k in ("run_ids", "attempt_ids", "request_ids"))
        if any(not part for part in identity):
            raise ValueError("Empty request/attempt identity")
        if prompt_id in groups and groups[prompt_id] != identity:
            raise ValueError(f"Multiple collection attempts for prompt {prompt_id}")
        groups[prompt_id] = identity
        request_key = (identity[0], identity[2])
        if request_key in request_owner and request_owner[request_key] != prompt_id:
            raise ValueError("A request is assigned to multiple prompts")
        request_owner[request_key] = prompt_id
        if row["family_kind"] == "topic":
            families[row["topic_family"]].add(row["split"])
    for family, splits in families.items():
        if len(splits) > 1:
            raise ValueError(f"Related-family leakage: {family} occurs in {sorted(splits)}")
    for prompt_id in groups:
        indices = np.flatnonzero(data["prompt_ids"] == prompt_id)
        for field in ("pass_indices", "draft_positions", "target_positions"):
            if (np.diff(data[field][indices]) <= 0).any():
                raise ValueError(f"Duplicate or out-of-order {field} for {prompt_id}")
    unresolved = []
    if (data["family_kinds"] == "source").any():
        unresolved.append("Public source-level families have no audited semantic grouping")
    if (data["categories"] == "multilingual").any():
        unresolved.append("Multilingual templates may be related across language-held-out splits")
    if strict_families and unresolved:
        raise ValueError("Unresolved family leakage risk: " + "; ".join(unresolved))
    for message in unresolved:
        warnings.warn(message, UserWarning, stacklevel=2)
    return unresolved


def history_links(data):
    """Previous *execution*, not merely previous retained row; -1 means reset."""
    previous = np.full(len(data["prompt_ids"]), -1, dtype=np.int64)
    gaps = np.zeros(len(previous), dtype=bool)
    last = {}
    for i, prompt in enumerate(data["prompt_ids"]):
        key = (str(prompt), str(data["run_ids"][i]), str(data["attempt_ids"][i]), str(data["request_ids"][i]))
        before = last.get(key)
        step = int(data["pass_indices"][i])
        if before is not None and data["pass_indices"][before] + 1 == step:
            previous[i] = before
        elif step > 0:
            gaps[i] = True
        last[key] = i
    return previous, gaps


def request_segments(data, mask):
    """Reset cache at each request and at each missing verification pass."""
    for prompt in dict.fromkeys(data["prompt_ids"][mask].tolist()):
        indices = np.flatnonzero(mask & (data["prompt_ids"] == prompt))
        cuts = np.flatnonzero(np.diff(data["pass_indices"][indices]) != 1) + 1
        yield from np.split(indices, cuts)


def load_dataset(path, *, strict_families=False):
    with np.load(path, allow_pickle=False) as source:
        data = {k: source[k] for k in source.files}
    if int(data.get('schema_version', -1)) != 3:
        raise ValueError('Missing/different dataset schema; rebuild the manifest-aware dataset with a workload hash')
    dataset_rows(data)
    validate_metadata(data, strict_families=strict_families)
    labels = data.get("Y", data.get("labels"))
    n = len(data["prompt_ids"])
    if labels is None or labels.shape != (n, 48, 128) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Invalid expert-demand labels")
    for field, shape in [("X", (n, 2, 2048)), ("routing", (n, 3, 48, 8)), ("scores", (n, 48, 128))]:
        if field in data and (data[field].shape != shape or not np.isfinite(data[field]).all()):
            raise ValueError(f"Invalid {field} shape/values")
    if "routing" in data and (not np.issubdtype(data["routing"].dtype, np.integer)
                              or not ((data["routing"] >= 0) & (data["routing"] < 128)).all()):
        raise ValueError("Invalid routed expert IDs")
    if "history" in data:
        links, gaps = history_links(data)
        if (data["history"].shape != labels.shape
                or not np.array_equal(data.get("history_available"), links >= 0)
                or not np.array_equal(data.get("history_gap"), gaps)):
            raise ValueError("Invalid history availability/gap metadata")
        for i, previous in enumerate(links):
            expected = labels[previous] if previous >= 0 else np.zeros((48, 128), dtype=labels.dtype)
            if not np.array_equal(data["history"][i], expected):
                raise ValueError("History leaks across a request/gap or uses a future/wrong pass")
    return data


def split_masks(data, split="validation", *, need_train=True):
    if split not in {"validation", "test"}:
        raise ValueError("Evaluation split must be validation or test")
    train = data["splits"] == "train"
    evaluation = data["splits"] == split
    if not evaluation.any() or (need_train and not train.any()):
        raise ValueError(f"Need nonempty train/{split} splits; never infer assignments from request IDs")
    return train, evaluation


def evaluation_args(default_dataset):
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path(default_dataset))
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--strict-families", action="store_true", help="Refuse unresolved semantic family risks")
    return parser


def metadata_subset(data, mask):
    return {**{k: data[k][mask] for k in ROW_METADATA}, "workload_sha256": data["workload_sha256"],
            **{k: data[k] for k in ("schema_version", "provenance_json", "workload_rows_json") if k in data}}


def save_npz(path, **arrays):
    """Atomic, exclusive publication without an extra in-memory compressed copy."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite dataset: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("xb") as output:
        np.savez_compressed(output, **arrays)
        output.flush()
        os.fsync(output.fileno())
    os.link(temporary, path)
    temporary.unlink()
    from collect_workload import sync_directory
    sync_directory(path.parent)
