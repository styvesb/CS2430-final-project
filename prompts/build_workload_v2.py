#!/usr/bin/env python3
"""Freeze v2 from local v1 snapshots; offline, CPU-only, and no overwrites."""

import argparse
import copy
import json
from pathlib import Path

from long_context_v2 import CASE_NOTES, REVIEW_NOTES
from validate_workload import LONG_MIN, LONG_MAX, load_rows, load_tokenizer, sha256, validate

ROOT = Path(__file__).resolve().parent.parent
INPUTS = ["prompts/public_workload_v1.jsonl", "prompts/custom_workload_v1.jsonl"]
OUTPUT_NAMES = ["public_workload_v2.jsonl", "custom_workload_v2.jsonl", "workload_v2.jsonl",
                "workload_v2.validation.json", "workload_v2.provenance.json", "workload_v2.sha256"]


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def jsonl_bytes(rows):
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")


def expand_case(row, tokenizer):
    original = row["prompt"]
    background, task = original.split("\n\nEvaluation note:\n", 1)
    notes = ["Supplementary synthetic dossier (v2):\n" + "\n\n".join(CASE_NOTES[row["topic_family"]])]
    for paragraph in REVIEW_NOTES:
        notes.append(paragraph)
        prompt = background + "\n\n" + "\n\n".join(notes) + "\n\nEvaluation note:\n" + task
        count = len(tokenizer.encode(prompt, add_special_tokens=False).ids)
        if LONG_MIN <= count <= LONG_MAX:
            return prompt
        if count > LONG_MAX:
            break
    raise ValueError(f"Cannot expand {row['id']} into the configured long-context range")


def build(tokenizer_path):
    tokenizer = load_tokenizer(tokenizer_path)
    components = []
    for name in INPUTS:
        records = copy.deepcopy(load_rows(ROOT / name))
        for row in records:
            row["family_kind"] = "source" if "public" in name else "topic"
            row["provenance"] = {"input_file": name, "input_sha256": sha256(ROOT / name),
                                 "input_record_id": row["id"],
                                 "transformation": "identity; metadata added"}
            if row["category"] == "long_context":
                row["prompt"] = expand_case(row, tokenizer)
                row["provenance"]["transformation"] = "original facts and task preserved; synthetic dossier v2 added"
        components.append(records)
    public, custom = components
    rows = public + custom
    report = validate(rows, tokenizer)
    if report["errors"]:
        raise ValueError("\n".join(report["errors"]))
    report["tokenizer_sha256"] = sha256(tokenizer_path)
    artifacts = {"public_workload_v2.jsonl": jsonl_bytes(public),
                 "custom_workload_v2.jsonl": jsonl_bytes(custom),
                 "workload_v2.jsonl": jsonl_bytes(rows)}
    import hashlib
    report["workload_sha256"] = hashlib.sha256(artifacts["workload_v2.jsonl"]).hexdigest()
    artifacts["workload_v2.validation.json"] = json_bytes(report)
    frozen = INPUTS + ["prompts/workload_v1.jsonl", "prompts/build_workload_v2.py",
                       "prompts/validate_workload.py", "prompts/long_context_v2.py"]
    hashes = {name: sha256(ROOT / name) for name in frozen}
    hashes[str(tokenizer_path.resolve().relative_to(ROOT))] = sha256(tokenizer_path)
    hashes.update({"prompts/" + name: hashlib.sha256(data).hexdigest() for name, data in artifacts.items()})
    metadata = {
        "schema_version": 2,
        "derivation": "Frozen local v1 rows are authoritative; no dataset fetching or resampling",
        "upstream": {"revision": None, "limitation": "v1 did not record dataset revisions; cannot recover them reliably",
                     "public_split": "train", "sampling_seed_in_v1_builder": 2430,
                     "configs": {"alpaca": None, "gsm8k": "main", "mbpp": "full", "arc": "ARC-Challenge"}},
        "custom": "Original custom v1 cases plus explicitly synthetic qualitative v2 dossier notes",
        "determinism": "Fixed row order and paragraph order; no randomness, timestamps, network, or model loading",
        "split_policy": "All v1 IDs, splits, source identities, categories, tasks and max_tokens preserved",
        "tokenization": {"library": "tokenizers", "tested_version": __import__("tokenizers").__version__,
                         "format": "raw prompt; add_special_tokens=False; no truncation or padding",
                         "context_window": 2048, "max_tokens": 128, "speculative_reserve": 2, "safety_reserve": 16},
        "leakage_status": "Declared topic groups checked; public semantic groups and cross-language templates unresolved",
        "sha256": dict(sorted(hashes.items())),
    }
    artifacts["workload_v2.provenance.json"] = json_bytes(metadata)
    artifacts["workload_v2.sha256"] = "".join(
        f"{hashlib.sha256(data).hexdigest()}  prompts/{name}\n"
        for name, data in sorted(artifacts.items())).encode("utf-8")
    return artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "prompts")
    parser.add_argument("--check", action="store_true", help="Regenerate in memory and compare frozen bytes")
    args = parser.parse_args()
    if not args.check:
        existing = [str(args.output_dir / n) for n in OUTPUT_NAMES if (args.output_dir / n).exists()]
        if existing:
            parser.error("Refusing to overwrite frozen files: " + ", ".join(existing))
    artifacts = build(ROOT / "models/qwen3-target/tokenizer.json")
    if args.check:
        for name, data in artifacts.items():
            if not (args.output_dir / name).is_file() or (args.output_dir / name).read_bytes() != data:
                parser.error(f"Frozen artifact differs: {name}")
        print("All six frozen v2 artifacts reproduce byte-for-byte.")
    else:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name, data in artifacts.items():
            with (args.output_dir / name).open("xb") as output:
                output.write(data)
        print("Created six frozen v2 artifacts in", args.output_dir)


if __name__ == "__main__":
    main()
