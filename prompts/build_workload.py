#!/usr/bin/env python3
"""Build a deterministic public-dataset workload for CS2430."""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from datasets import load_dataset

SEED = 2430
OUTPUT = Path(__file__).parent / "public_workload_v1.jsonl"

SOURCES = [
    ("alpaca", "tatsu-lab/alpaca", None, 150, "general"),
    ("gsm8k", "openai/gsm8k", "main", 100, "math"),
    ("mbpp", "google-research-datasets/mbpp", "full", 100, "coding"),
    ("arc", "allenai/ai2_arc", "ARC-Challenge", 50, "reasoning"),
]


def format_prompt(source, example):
    if source == "alpaca":
        instruction = example["instruction"].strip()
        context = example["input"].strip()
        return f"{instruction}\n\nInput:\n{context}" if context else instruction

    if source == "gsm8k":
        return example["question"].strip() + "\n\nSolve step by step."

    if source == "mbpp":
        return example["text"].strip() + "\n\nWrite a Python solution."

    if source == "arc":
        choices = example["choices"]
        options = "\n".join(
            f"{label}. {text}"
            for label, text in zip(choices["label"], choices["text"])
        )
        return (
            f"{example['question']}\n\n"
            f"{options}\n\n"
            "Choose the best answer and explain your reasoning."
        )

    raise ValueError(f"Unknown source: {source}")


def main():
    rng = random.Random(SEED)
    records = []

    for source, dataset_name, config, count, category in SOURCES:
        print(f"Loading {dataset_name}...")
        ds = load_dataset(dataset_name, config, split="train")

        selected = rng.sample(range(len(ds)), count)

        for index in selected:
            example = ds[index]
            prompt = format_prompt(source, example)

            records.append({
                "id": f"{source}_{index:06d}",
                "category": category,
                "topic_family": source,
                "source": dataset_name,
                "source_id": str(example.get("task_id", example.get("id", index))),
                "split": None,
                "prompt": prompt,
                "max_tokens": 128,
            })

    # Assign fixed request-level splits.
    rng.shuffle(records)

    for i, record in enumerate(records):
        record["split"] = (
            "train" if i < 280
            else "validation" if i < 340
            else "test"
        )

    # Restore deterministic ordering by ID.
    records.sort(key=lambda r: r["id"])

    assert len(records) == 400
    assert len({r["id"] for r in records}) == 400
    assert all(r["prompt"].strip() for r in records)

    OUTPUT.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )

    digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()

    print(f"\nSaved {len(records)} prompts to {OUTPUT}")
    print("Categories:", dict(Counter(r["category"] for r in records)))
    print("Splits:", dict(Counter(r["split"] for r in records)))
    print("SHA256:", digest)


if __name__ == "__main__":
    main()
