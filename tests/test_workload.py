"""CPU-only validation, preservation, and corruption regression tests."""

import copy
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "prompts"))
from validate_workload import load_rows, load_tokenizer, normalize, validate, verify_freeze


class WorkloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = load_tokenizer(ROOT / "models/qwen3-target/tokenizer.json")
        cls.rows = load_rows(ROOT / "prompts/workload_v2.jsonl")

    def small(self, rows):
        return validate(rows, self.tokenizer, check_composition=False)

    def row(self, identifier="fixture", **updates):
        result = {"id": identifier, "category": "general", "topic_family": identifier,
                  "family_kind": "topic", "source": "test", "source_id": identifier,
                  "split": "train", "prompt": "Explain how to measure the reliability of a public service.",
                  "max_tokens": 128}
        result.update(updates)
        return result

    def test_frozen_workload_valid(self):
        report = validate(self.rows, self.tokenizer)
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["splits"], {"train": 350, "validation": 75, "test": 75})
        self.assertEqual(verify_freeze(ROOT / "prompts/workload_v2.provenance.json"), [])
        # Other correctness tests legitimately import CPU PyTorch. Check this
        # validator's dependency boundary in a fresh interpreter instead.
        result = subprocess.run([sys.executable, '-c', '''
import sys
from pathlib import Path
sys.path.insert(0, 'prompts')
from validate_workload import load_rows, load_tokenizer, validate
validate(load_rows(Path('prompts/workload_v2.jsonl')),
         load_tokenizer(Path('models/qwen3-target/tokenizer.json')))
assert 'torch' not in sys.modules and 'vllm' not in sys.modules
'''], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_v1_content_and_splits_preserved(self):
        original = load_rows(ROOT / "prompts/workload_v1.jsonl")
        components = load_rows(ROOT / "prompts/public_workload_v1.jsonl") + load_rows(
            ROOT / "prompts/custom_workload_v1.jsonl")
        self.assertEqual(original, components)
        self.assertEqual(len(original), len(self.rows))
        changed = 0
        for before, after in zip(original, self.rows):
            for key, value in before.items():
                if key != "prompt":
                    self.assertEqual(after[key], value)
            if before["category"] == "long_context":
                background, task = before["prompt"].split("\n\nEvaluation note:\n", 1)
                self.assertTrue(after["prompt"].startswith(background + "\n\n"))
                self.assertTrue(after["prompt"].endswith("\n\nEvaluation note:\n" + task))
                changed += after["prompt"] != before["prompt"]
            else:
                self.assertEqual(after["prompt"], before["prompt"])
        self.assertEqual(changed, 40)

    def test_schema_rejects_bad_types_and_missing_fields(self):
        for field, value in [("id", None), ("prompt", "  "), ("split", "dev"),
                             ("category", "unknown"), ("max_tokens", True),
                             ("max_tokens", 0), ("max_tokens", "128")]:
            with self.subTest(field=field, value=value):
                self.assertTrue(self.small([self.row(**{field: value})])["errors"])
        self.assertTrue(self.small([None])["errors"])

    def test_duplicate_ids_and_normalized_text(self):
        a = self.row()
        b = self.row("other", prompt="  EXPLAIN\n how to measure the reliability of a public service.  ")
        self.assertTrue(any("normalized duplicate" in e for e in self.small([a, b])["errors"]))
        self.assertTrue(any("duplicate ID" in e for e in self.small([a, a])["errors"]))
        self.assertEqual(normalize("Ａ  B\nC"), "a b c")

    def test_family_leakage_across_categories(self):
        a = self.row("one", topic_family="shared")
        b = self.row("two", topic_family="shared", split="test", category="coding",
                     prompt="Write a Python routine to compare two lists of numbers.")
        self.assertTrue(any("Family leakage" in e for e in self.small([a, b])["errors"]))
        b["split"] = "train"
        self.assertEqual(self.small([a, b])["errors"], [])

    def test_unresolved_source_family_warns(self):
        report = self.small([self.row(family_kind="source")])
        self.assertTrue(any("unresolved" in w for w in report["warnings"]))

    def test_context_and_long_context_bounds(self):
        self.assertTrue(any("context budget exceeded" in e for e in self.small([
            self.row(prompt="word " * 2000)])["errors"]))
        self.assertTrue(any("long_context input" in e for e in self.small([
            self.row(category="long_context")])["errors"]))
        self.assertEqual(self.small([self.row(max_tokens=1800)])["errors"], [])

    def test_composition_rejects_split_drift(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["split"] = "test" if rows[0]["split"] != "test" else "train"
        self.assertTrue(any("Split distribution mismatch" in e
                            for e in validate(rows, self.tokenizer)["errors"]))

    def test_cross_split_near_duplicate_screen(self):
        a = self.row("one", prompt="one two three four five six seven eight nine ten eleven twelve")
        b = self.row("two", split="test", prompt=a["prompt"] + " thirteen")
        self.assertTrue(any("near duplicate" in w for w in self.small([a, b])["warnings"]))

    def test_malformed_jsonl(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.jsonl"
            for text in ['{"id":\n', '{}\n\n']:
                path.write_text(text)
                with self.assertRaises(ValueError):
                    load_rows(path)

    def test_freeze_detects_changed_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "prompts").mkdir()
            meta = root / "prompts/freeze.json"
            meta.write_text(json.dumps({"sha256": {"missing.jsonl": "0" * 64}}))
            self.assertTrue(verify_freeze(meta))


if __name__ == "__main__":
    unittest.main()
