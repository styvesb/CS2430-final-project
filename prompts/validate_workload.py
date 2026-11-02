#!/usr/bin/env python3
"""CPU-only, offline workload validation. Never imports torch or vLLM."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import unicodedata

SPLITS = {"train": 350, "validation": 75, "test": 75}
CATEGORIES = {"general": 150, "math": 100, "coding": 100, "reasoning": 50,
              "long_context": 40, "multilingual": 30, "related_requests": 30}
CONTEXT_WINDOW = 2048
SPECULATIVE_TOKENS = 2
SAFETY_TOKENS = 16
LONG_MIN = 1400
LONG_MAX = 1800


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def load_rows(path):
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            raise ValueError(f"{path}:{number}: blank JSONL record")
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
    return rows


def load_tokenizer(path):
    # The Rust tokenizer reads only tokenizer.json, with no network or model code.
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def distribution(values):
    values = sorted(values)
    if not values:
        return {}
    return {"count": len(values), "min": values[0],
            "p50": values[round((len(values) - 1) * .50)],
            "p95": values[round((len(values) - 1) * .95)], "max": values[-1]}


def validate(rows, tokenizer, *, check_composition=True):
    errors, warnings = [], []
    ids, prompts, families, source_ids = {}, {}, defaultdict(set), {}
    counts, lengths, token_lengths = Counter(), defaultdict(list), defaultdict(list)
    valid = []
    required = ("id", "category", "topic_family", "source", "source_id", "split", "prompt")
    for number, row in enumerate(rows, 1):
        label = f"record {number}"
        if not isinstance(row, dict):
            errors.append(f"{label}: expected object")
            continue
        if any(not isinstance(row.get(k), str) or not row[k].strip() for k in required):
            errors.append(f"{label}: required fields must be nonempty strings: {required}")
            continue
        label = row["id"]
        if row["split"] not in SPLITS or row["category"] not in CATEGORIES:
            errors.append(f"{label}: unknown split/category")
            continue
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", label):
            errors.append(f"{label}: ID must be a portable identifier")
        budget = row.get("max_tokens")
        if type(budget) is not int or budget <= 0:
            errors.append(f"{label}: max_tokens must be a positive integer")
            continue
        if label in ids:
            errors.append(f"{label}: duplicate ID")
        ids[label] = number
        text = normalize(row["prompt"])
        if text in prompts:
            errors.append(f"{label}: normalized duplicate of {prompts[text]}")
        prompts[text] = label
        source_key = (row["source"], row["source_id"])
        if source_key in source_ids:
            errors.append(f"{label}: duplicate source identity with {source_ids[source_key]}")
        source_ids[source_key] = label
        kind = row.get("family_kind", "source" if row["source"] in {
            "tatsu-lab/alpaca", "openai/gsm8k", "google-research-datasets/mbpp",
            "allenai/ai2_arc"} else "topic")
        if kind not in {"source", "topic"}:
            errors.append(f"{label}: unknown family_kind")
        families[(kind, row["topic_family"])].add(row["split"])
        if "provenance" in row:
            provenance = row["provenance"]
            if (not isinstance(provenance, dict)
                    or provenance.get("input_record_id") != label
                    or not isinstance(provenance.get("input_file"), str)
                    or not re.fullmatch(r"[a-f0-9]{64}", str(provenance.get("input_sha256", "")))):
                errors.append(f"{label}: invalid provenance")
        tokens = len(tokenizer.encode(row["prompt"], add_special_tokens=False).ids)
        if tokens + budget + SPECULATIVE_TOKENS + SAFETY_TOKENS > CONTEXT_WINDOW:
            errors.append(f"{label}: context budget exceeded ({tokens} input + {budget} output"
                          f" + {SPECULATIVE_TOKENS} speculative + {SAFETY_TOKENS} safety)")
        if row["category"] == "long_context" and not LONG_MIN <= tokens <= LONG_MAX:
            errors.append(f"{label}: long_context input has {tokens} tokens; expected {LONG_MIN}..{LONG_MAX}")
        if tokens < 8:
            warnings.append(f"{label}: unusually short input ({tokens} tokens); review task quality")
        counts[(row["category"], row["split"])] += 1
        lengths["all"].append(len(row["prompt"]))
        lengths[row["category"]].append(len(row["prompt"]))
        token_lengths["all"].append(tokens)
        token_lengths[row["category"]].append(tokens)
        valid.append(row)
    if check_composition:
        if len(rows) != 500:
            errors.append(f"Expected 500 records; found {len(rows)}")
        split_counts = Counter(r["split"] for r in valid)
        category_counts = Counter(r["category"] for r in valid)
        if split_counts != SPLITS:
            errors.append(f"Split distribution mismatch: {dict(split_counts)} != {SPLITS}")
        if category_counts != CATEGORIES:
            errors.append(f"Category distribution mismatch: {dict(category_counts)} != {CATEGORIES}")
        public = sum(r["source"] in {"tatsu-lab/alpaca", "openai/gsm8k",
                     "google-research-datasets/mbpp", "allenai/ai2_arc"} for r in valid)
        if public != 400 or len(valid) - public != 100:
            errors.append("Expected 400 public and 100 custom records")
    for (kind, family), splits in sorted(families.items()):
        if kind == "topic" and len(splits) > 1:
            errors.append(f"Family leakage: {family} occurs in {sorted(splits)}")
        elif kind == "source":
            warnings.append(f"{family}: dataset-level family is unresolved; semantic family leakage is unchecked")
    # Screening only: it cannot certify semantic or cross-language independence.
    shingles = []
    for row in valid:
        words = re.findall(r"\w+", normalize(row["prompt"]))
        shingles.append(set(zip(*(words[i:] for i in range(5)))))
    for i, left in enumerate(valid):
        for j in range(i):
            right = valid[j]
            if left["split"] == right["split"] or not shingles[i] or not shingles[j]:
                continue
            union = shingles[i] | shingles[j]
            similarity = len(shingles[i] & shingles[j]) / len(union)
            if similarity >= .65:
                warnings.append(f"Cross-split near duplicate: {right['id']} / {left['id']}"
                                f" (5-word Jaccard={similarity:.3f}); review required")
    if any(r["category"] == "multilingual" for r in valid):
        warnings.append("Multilingual task templates recur across language-held-out splits;"
                        " cross-language semantic leakage has not been ruled out")
    return {"valid": not errors, "errors": errors, "warnings": warnings,
            "records": len(rows), "splits": dict(Counter(r["split"] for r in valid)),
            "categories": dict(Counter(r["category"] for r in valid)),
            "category_splits": {category: {split: counts[(category, split)] for split in SPLITS}
                                for category in CATEGORIES},
            "characters": {k: distribution(v) for k, v in sorted(lengths.items())},
            "input_tokens": {k: distribution(v) for k, v in sorted(token_lengths.items())},
            "max_tokens": dict(sorted(Counter(r["max_tokens"] for r in valid).items())),
            "policy": {"context_window": CONTEXT_WINDOW, "speculative_reserve": SPECULATIVE_TOKENS,
                       "safety_reserve": SAFETY_TOKENS, "prompt_format": "raw; no chat template or special tokens",
                       "long_context_min": LONG_MIN, "long_context_max": LONG_MAX,
                       "normalization": "Unicode NFKC, casefold, whitespace collapse",
                       "near_duplicate_threshold": .65}}


def verify_freeze(path):
    """Check source, code, tokenizer, and generated artifact hashes from metadata."""
    path = Path(path).resolve()
    metadata = json.loads(path.read_text())
    root = path.parent.parent
    errors = []
    for name, digest in metadata["sha256"].items():
        candidate = root / name
        if not candidate.is_file() or sha256(candidate) != digest:
            errors.append(f"Freeze checksum mismatch: {name}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", type=Path)
    parser.add_argument("--tokenizer", type=Path, default=Path("models/qwen3-target/tokenizer.json"))
    parser.add_argument("--freeze", type=Path, help="Also verify frozen provenance and artifact hashes")
    parser.add_argument("--strict-warnings", action="store_true")
    args = parser.parse_args()
    try:
        result = validate(load_rows(args.workload), load_tokenizer(args.tokenizer))
        if args.freeze:
            result["errors"].extend(verify_freeze(args.freeze))
        result["valid"] = not result["errors"]
        result["workload_sha256"] = sha256(args.workload)
        result["tokenizer_sha256"] = sha256(args.tokenizer)
    except (ValueError, OSError, KeyError) as exc:
        result = {"valid": False, "errors": [str(exc)], "warnings": []}
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 1 if result["errors"] or (args.strict_warnings and result["warnings"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
