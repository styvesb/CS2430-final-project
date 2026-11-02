"""CPU-only collector recovery tests using synthetic traces, never a real engine."""

import copy
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import collect_workload as collector


class FakeTokenizer:
    def encode(self, prompt, add_special_tokens=False):
        return SimpleNamespace(ids=[11, 12, 13, 14])


def write_traces(capture, internal, tokens, *, mismatch=False):
    for sub in ["draft_traces", "raw_routing"]:
        (capture / sub).mkdir(exist_ok=True)
    for position, inputs, proposal in [(0, tokens, [21, 22]), (len(tokens), [20, 21, 22], [31, 32])]:
        draft = capture / "draft_traces" / f"draft_{uuid.uuid4().hex}.npz"
        route = capture / "raw_routing" / f"step_{uuid.uuid4().hex}.npz"
        np.savez_compressed(draft, request_ids=np.asarray([internal]), token_starts=np.asarray([position]),
                            features=np.zeros((1, 2, 2048), dtype=np.float32),
                            draft_tokens=np.asarray([proposal]))
        np.savez_compressed(route, request_ids=np.asarray(["wrong" if mismatch else internal]),
                            token_starts=np.asarray([position]), input_ids=np.asarray(inputs),
                            query_start_loc=np.asarray([0, len(inputs)]),
                            routing=np.broadcast_to(np.arange(8, dtype=np.uint8), (len(inputs), 48, 8)))


class FakeBackend:
    def __init__(self, settings, *, interrupt=False, mismatch=False):
        self.capture = Path(os.environ["CS2430_TRACE_DIR"])
        self.interrupt, self.mismatch = interrupt, mismatch
        self.closed = False
        self.budgets = []

    def submit(self, external, tokens, budget):
        self.external, self.tokens = external, tokens
        self.budgets.append(budget)
        # Submission may execute before submit returns; intent must already exist.
        run_dir = self.capture.parents[2]
        intents = list((run_dir / "attempts").glob("*/*/attempt.json"))
        if not any(json.loads(p.read_text())["external_request_id"] == external for p in intents):
            raise AssertionError("Submission occurred before durable intent")
        self.internal = external + "-abcdef01"
        write_traces(self.capture, self.internal, tokens, mismatch=self.mismatch)
        return self.internal

    def finish(self, external):
        if self.interrupt:
            raise KeyboardInterrupt("synthetic interruption")
        return {"finished": True, "text": "synthetic response", "token_ids": [20, 21, 22, 31],
                "finish_reason": "length", "stop_reason": None, "prompt_token_ids": self.tokens}

    def barrier(self, capture):
        if self.capture != capture:
            raise AssertionError("capture root changed")

    def close(self):
        self.closed = True


class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.run_dir = self.root / "run"
        self.rows = [{"id": f"prompt_{i}", "prompt": f"fixture {i}", "category": "general",
                      "split": "train" if i == 0 else "test", "topic_family": f"fixture_{i}",
                      "source": "synthetic_test", "source_id": str(i), "max_tokens": 8 if i == 0 else 16} for i in range(2)]
        source = self.root / "workload.jsonl"
        source.write_text("".join(json.dumps(r) + "\n" for r in self.rows))
        self.config = {"workload": {"path": str(source), "sha256": collector.sha256(source)},
                       "settings": collector.inference_settings(2430)}
        self.tokenizer = FakeTokenizer()

    def tearDown(self):
        self.temporary.cleanup()

    def run_object(self, resume=False, config=None):
        return collector.Run(self.run_dir, self.rows, config or self.config, resume=resume)

    def execute(self, run, rows=None, factory=FakeBackend):
        with redirect_stdout(io.StringIO()):
            collector.execute(run, self.rows if rows is None else rows, self.tokenizer, factory)

    def test_one_engine_multiple_requests_and_exact_mapping(self):
        run = self.run_object()
        run.checkpoint()
        engines = []
        def factory(settings):
            engine = FakeBackend(settings)
            engines.append(engine)
            return engine
        self.execute(run, factory=factory)
        self.assertEqual(len(engines), 1)
        self.assertEqual(engines[0].budgets, [8, 16])
        self.assertTrue(engines[0].closed)
        resumed = self.run_object(resume=True)
        self.assertEqual(set(resumed.recover(self.tokenizer)), {"prompt_0", "prompt_1"})
        for marker in self.run_dir.glob("attempts/*/*/complete.json"):
            completion = collector.read_sealed(marker)
            self.assertEqual(len(completion["trace_inventory"]), 4)
            self.assertEqual(completion["trace_validation"]["full_verifications"], 1)

    def test_interruption_preserves_and_retries_in_fresh_attempt(self):
        run = self.run_object()
        run.checkpoint()
        with self.assertRaises(KeyboardInterrupt):
            self.execute(run, [self.rows[0]], lambda settings: FakeBackend(settings, interrupt=True))
        original_files = {str(p.relative_to(self.run_dir)): p.read_bytes()
                          for p in self.run_dir.rglob("*") if p.is_file() and p.name != "checkpoint.json"}
        resumed = self.run_object(resume=True)
        self.assertEqual(resumed.recover(self.tokenizer), {})
        self.execute(resumed, [self.rows[0]])
        self.assertEqual(len(list((self.run_dir / "attempts/prompt_0").iterdir())), 2)
        self.assertEqual(len(list((self.run_dir / "sessions").iterdir())), 2)
        for relative, data in original_files.items():
            self.assertEqual((self.run_dir / relative).read_bytes(), data)
        self.assertEqual(set(self.run_object(resume=True).recover(self.tokenizer)), {"prompt_0"})

    def test_crash_after_submit_before_internal_mapping_is_retryable(self):
        run = self.run_object()
        run.checkpoint()
        class DiesOnSubmit(FakeBackend):
            def submit(self, *args):
                super().submit(*args)
                raise KeyboardInterrupt("after queueing, before mapping")
        with self.assertRaises(KeyboardInterrupt):
            self.execute(run, [self.rows[0]], DiesOnSubmit)
        self.assertEqual(len(list(self.run_dir.glob("sessions/*/capture/*/*.npz"))), 4)
        self.assertEqual(list(self.run_dir.glob("attempts/*/*/request.json")), [])
        resumed = self.run_object(resume=True)
        self.assertEqual(resumed.recover(self.tokenizer), {})
        self.execute(resumed, [self.rows[0]])
        self.assertEqual(set(resumed.completed), {"prompt_0"})

    def test_abrupt_process_exit_leaves_retryable_intent_and_raw_traces(self):
        run = self.run_object()
        run.checkpoint()
        script = """
import json, os, sys
from pathlib import Path
import collect_workload as c
sys.path.insert(0, str(c.ROOT / 'tests'))
from test_collector import FakeBackend, FakeTokenizer
run_dir = Path(sys.argv[1])
config = c.read_sealed(run_dir / 'manifest.json')['configuration']
rows = c.load_rows(Path(config['workload']['path']))
run = c.Run(run_dir, rows, config, resume=True)
class AbruptExit(FakeBackend):
    def finish(self, external):
        os._exit(73)
c.execute(run, rows[:1], FakeTokenizer(), AbruptExit)
"""
        result = subprocess.run([sys.executable, "-B", "-c", script, str(self.run_dir)],
                                cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(result.returncode, 73, result.stderr)
        self.assertTrue(list(self.run_dir.glob("attempts/*/*/attempt.json")))
        self.assertTrue(list(self.run_dir.glob("attempts/*/*/request.json")))
        self.assertEqual(list(self.run_dir.glob("attempts/*/*/error.json")), [])
        self.assertEqual(len(list(self.run_dir.glob("sessions/*/capture/*/*.npz"))), 4)
        resumed = self.run_object(resume=True)
        self.assertEqual(resumed.recover(self.tokenizer), {})
        self.execute(resumed, [self.rows[0]])
        self.assertEqual(set(self.run_object(resume=True).recover(self.tokenizer)), {"prompt_0"})

    def test_completion_recovers_if_checkpoint_update_interrupted(self):
        run = self.run_object()
        run.checkpoint()
        old_checkpoint = (self.run_dir / "checkpoint.json").read_bytes()
        with patch.object(run, "checkpoint", side_effect=OSError("simulated publication failure")):
            with self.assertRaises(OSError):
                self.execute(run, [self.rows[0]])
        self.assertEqual((self.run_dir / "checkpoint.json").read_bytes(), old_checkpoint)
        self.assertEqual(set(self.run_object(resume=True).recover(self.tokenizer)), {"prompt_0"})

    def test_tampered_output_is_not_skipped(self):
        run = self.run_object()
        self.execute(run, [self.rows[0]])
        result = next(self.run_dir.glob("attempts/*/*/result.json"))
        result.write_text(result.read_text().replace("synthetic response", "changed response"))
        resumed = self.run_object(resume=True)
        self.assertEqual(resumed.recover(self.tokenizer), {})
        self.assertTrue(resumed.invalid)
        self.execute(resumed, [self.rows[0]])
        self.assertTrue(result.exists())
        self.assertEqual(len(list(self.run_dir.glob("attempts/prompt_0/*/attempt.json"))), 2)

    def test_corrupt_trace_retries_and_never_mixes(self):
        run = self.run_object()
        self.execute(run, [self.rows[0]])
        trace = next(self.run_dir.glob("attempts/*/*/draft_traces/*.npz"))
        trace.write_bytes(b"interrupted NPZ")
        resumed = self.run_object(resume=True)
        self.assertEqual(resumed.recover(self.tokenizer), {})
        self.execute(resumed, [self.rows[0]])
        self.assertEqual(trace.read_bytes(), b"interrupted NPZ")

    def test_wrong_request_id_refuses_completion(self):
        run = self.run_object()
        with self.assertRaisesRegex(collector.CollectionError, "Unexpected request ID"):
            self.execute(run, [self.rows[0]], lambda s: FakeBackend(s, mismatch=True))
        self.assertEqual(list(self.run_dir.glob("attempts/*/*/complete.json")), [])
        self.assertTrue(list(self.run_dir.glob("attempts/*/*/error.json")))

    def test_output_retained_when_post_request_worker_check_fails(self):
        run = self.run_object()
        class FailsAfterOutput(FakeBackend):
            checks = 0
            def barrier(self, capture):
                self.checks += 1
                if self.checks > 1:
                    raise collector.CollectionError("worker capture path mismatch")
                super().barrier(capture)
        with self.assertRaisesRegex(collector.CollectionError, "worker capture path mismatch"):
            self.execute(run, [self.rows[0]], FailsAfterOutput)
        self.assertTrue(list(self.run_dir.glob("attempts/*/*/result.json")))
        self.assertEqual(list(self.run_dir.glob("attempts/*/*/complete.json")), [])

    def test_duplicate_ids_refused_before_run_creation(self):
        with self.assertRaisesRegex(collector.CollectionError, "Duplicate prompt IDs"):
            collector.Run(self.run_dir, [self.rows[0], self.rows[0]], self.config)
        self.assertFalse(self.run_dir.exists())

    def test_workload_change_after_preflight_refused(self):
        source = Path(self.config["workload"]["path"])
        source.write_text(source.read_text() + "\n")
        with self.assertRaisesRegex(collector.CollectionError, "changed after preflight"):
            self.run_object()
        self.assertFalse(self.run_dir.exists())

    def test_incompatible_resume_and_existing_data_refused(self):
        run = self.run_object()
        original = (self.run_dir / "manifest.json").read_bytes()
        for key, value in [("settings", collector.inference_settings(99)), ("extra_provenance", "changed")]:
            config = copy.deepcopy(self.config)
            config[key] = value
            with self.assertRaisesRegex(collector.CollectionError, "Incompatible resume"):
                self.run_object(resume=True, config=config)
        with self.assertRaisesRegex(collector.CollectionError, "already exists"):
            self.run_object()
        self.assertEqual((self.run_dir / "manifest.json").read_bytes(), original)

    def test_corrupt_checkpoint_refused_without_replacement(self):
        run = self.run_object()
        run.checkpoint()
        path = self.run_dir / "checkpoint.json"
        data = json.loads(path.read_text())
        data["payload"]["completed"]["unknown"] = {}
        path.write_text(json.dumps(data))
        damaged = path.read_bytes()
        with self.assertRaisesRegex(collector.CollectionError, "checksum mismatch"):
            self.run_object(resume=True).recover(self.tokenizer)
        self.assertEqual(path.read_bytes(), damaged)

    def test_atomic_checkpoint_retains_previous_file_on_interruption(self):
        run = self.run_object()
        run.checkpoint()
        path = self.run_dir / "checkpoint.json"
        previous = path.read_bytes()
        with patch.object(collector.os, "replace", side_effect=OSError("interrupted replace")):
            with self.assertRaises(OSError):
                run.checkpoint()
        self.assertEqual(path.read_bytes(), previous)
        self.assertEqual(collector.read_sealed(path)["completed"], {})

    def test_checkpoint_marker_missing_is_retried(self):
        run = self.run_object()
        self.execute(run, [self.rows[0]])
        marker = next(self.run_dir.glob("attempts/*/*/complete.json"))
        marker.rename(marker.with_name("complete.saved.json"))
        resumed = self.run_object(resume=True)
        self.assertEqual(resumed.recover(self.tokenizer), {})
        self.assertTrue(resumed.invalid)

    def test_lock_and_exclusive_metadata(self):
        self.run_object()
        with collector.run_lock(self.run_dir):
            with self.assertRaisesRegex(collector.CollectionError, "lock"):
                with collector.run_lock(self.run_dir):
                    pass
        with self.assertRaises(FileExistsError):
            collector.write_json(self.run_dir / "manifest.json", {})

    def test_empty_selection_does_not_initialize_engine(self):
        run = self.run_object()
        with patch.object(collector, "VLLMBackend", side_effect=AssertionError("GPU initialization")):
            self.execute(run, [], lambda settings: self.fail("Engine factory called"))
        self.assertFalse((self.run_dir / "sessions").exists())

    def test_dry_run_is_read_only_and_does_not_import_gpu_modules(self):
        script = """
import sys
from pathlib import Path
import collect_workload as c
status = c.main(['--dry-run', '--limit', '2', '--run-dir', sys.argv[1]])
assert status == 0
assert 'vllm' not in sys.modules and 'torch' not in sys.modules
assert not Path(sys.argv[1]).exists()
"""
        result = subprocess.run([sys.executable, "-B", "-c", script, str(self.run_dir)],
                                cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(len(report["selected_ids"]), 2)
        self.assertEqual(report["pending"], 500)

    def test_resume_dry_run_revalidates_and_is_read_only(self):
        rows, tokenizer, config, warnings = collector.preflight(ROOT / "prompts/workload_v2.jsonl", 2430)
        run = collector.Run(self.run_dir, rows, config)
        with redirect_stdout(io.StringIO()):
            collector.execute(run, rows[:1], tokenizer, FakeBackend)
        before = {str(p.relative_to(self.run_dir)): p.read_bytes()
                  for p in self.run_dir.rglob("*") if p.is_file()}
        output = io.StringIO()
        with redirect_stdout(output):
            status = collector.main(["--run-dir", str(self.run_dir), "--resume", "--dry-run", "--limit", "2"])
        self.assertEqual(status, 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["validated_completed"], 1)
        self.assertEqual(report["pending"], 499)
        self.assertEqual(report["selected_ids"], [rows[1]["id"], rows[2]["id"]])
        after = {str(p.relative_to(self.run_dir)): p.read_bytes()
                 for p in self.run_dir.rglob("*") if p.is_file()}
        self.assertEqual(before, after)

    def test_limit_counts_pending_requests_and_resume_skips_validated(self):
        run = self.run_object()
        self.execute(run, [self.rows[0]])
        real_execute = collector.execute
        def fake_execute(run, selected, tokenizer):
            self.assertEqual([r["id"] for r in selected], ["prompt_1"])
            real_execute(run, selected, tokenizer, FakeBackend)
        with patch.object(collector, "preflight", return_value=(self.rows, self.tokenizer, self.config, [])), \
             patch.object(collector, "execute", side_effect=fake_execute), redirect_stdout(io.StringIO()):
            self.assertEqual(collector.main(["--run-dir", str(self.run_dir), "--resume", "--limit", "1"]), 0)
        self.assertEqual(set(self.run_object(resume=True).recover(self.tokenizer)), {"prompt_0", "prompt_1"})

    def test_adapter_api_without_importing_vllm(self):
        backend = collector.VLLMBackend.__new__(collector.VLLMBackend)
        backend.settings = self.config["settings"]
        backend.sampling_class = lambda **kwargs: kwargs
        final = SimpleNamespace(request_id="external", finished=True, error=None, prompt_token_ids=[11, 12],
                                outputs=[SimpleNamespace(text="text", token_ids=[20], finish_reason="stop", stop_reason=None)])
        class Engine:
            active = False
            def reset_prefix_cache(self):
                self.reset_called = True
                return True
            def has_unfinished_requests(self):
                return self.active
            def add_request(self, external, prompt, params):
                self.received = external, prompt, params
                self.active = True
                return external + "-12345678"
            def step(self):
                self.active = False
                return [final]
        backend.engine = Engine()
        self.assertEqual(backend.submit("external", [11, 12], 17), "external-12345678")
        self.assertTrue(backend.engine.reset_called)
        external, prompt, params = backend.engine.received
        self.assertEqual(prompt, {"prompt_token_ids": [11, 12]})
        self.assertEqual(params["max_tokens"], 17)
        self.assertEqual(params["seed"], 2430)
        self.assertEqual(backend.finish("external")["finish_reason"], "stop")
        backend.engine.reset_prefix_cache = lambda: False
        with self.assertRaisesRegex(collector.CollectionError, "Could not reset prefix cache"):
            backend.submit("blocked", [11, 12], 17)
        self.assertEqual(backend.engine.received[0], "external")

    def test_prompt_selection_rejects_duplicates_unknown_and_keeps_manifest_order(self):
        self.assertEqual(collector.scope_rows(self.rows, ["prompt_1", "prompt_0"]), self.rows)
        self.assertEqual(collector.scope_rows(self.rows, ["prompt_1"]), self.rows[1:])
        for ids in [["prompt_0", "prompt_0"], ["nonexistent"]]:
            with self.assertRaises(collector.CollectionError):
                collector.scope_rows(self.rows, ids)

    def test_barrier_uses_named_rpc_without_pickle(self):
        backend = collector.VLLMBackend.__new__(collector.VLLMBackend)
        calls = []
        backend.llm = SimpleNamespace(collective_rpc=lambda method, **kwargs: calls.append((method, kwargs)))
        with patch.dict(os.environ, {"CS2430_TRACE_DIR": str(self.root)}):
            backend.barrier(self.root)
        self.assertEqual(calls, [("check_health", {"timeout": 60})])

    def test_selected_run_cannot_expand_on_resume(self):
        real_execute = collector.execute
        def fake_execute(run, selected, tokenizer):
            self.assertEqual([r["id"] for r in selected], ["prompt_1"])
            real_execute(run, selected, tokenizer, FakeBackend)
        with patch.object(collector, "preflight", side_effect=lambda *args: (
                self.rows, self.tokenizer, copy.deepcopy(self.config), [])), \
             patch.object(collector, "execute", side_effect=fake_execute), redirect_stdout(io.StringIO()):
            self.assertEqual(collector.main(["--run-dir", str(self.run_dir), "--prompt-ids", "prompt_1"]), 0)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(collector.main(["--run-dir", str(self.run_dir), "--resume", "--dry-run"]), 1)
            report = io.StringIO()
            with redirect_stdout(report):
                self.assertEqual(collector.main(["--run-dir", str(self.run_dir), "--resume", "--dry-run",
                                                 "--prompt-ids", "prompt_1"]), 0)
            self.assertEqual(json.loads(report.getvalue())["selected_ids"], [])

    def test_duplicate_trace_positions_refused(self):
        capture = self.root / "capture"
        capture.mkdir()
        write_traces(capture, "internal", self.tokenizer.encode("").ids)
        source = next((capture / "draft_traces").glob("*.npz"))
        (source.parent / f"draft_{uuid.uuid4().hex}.npz").write_bytes(source.read_bytes())
        with self.assertRaisesRegex(collector.CollectionError, "Duplicate trace position"):
            collector.inspect_traces(collector.trace_paths(capture), "internal", self.tokenizer.encode("").ids)

    def test_existing_dataset_builder_aligns_completed_attempt(self):
        run = self.run_object()
        self.execute(run, [self.rows[0]])
        attempt = next(self.run_dir.glob("attempts/*/*/complete.json")).parent
        result = subprocess.run([sys.executable, "-B", str(ROOT / "build_dataset_v2.py"),
                                 "--run-dir", str(attempt)], cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        request = json.loads((attempt / "request.json").read_text())
        with np.load(attempt / "eagle3_expert_demand_v2.npz", allow_pickle=False) as data:
            self.assertEqual(data["X"].shape, (1, 2, 2048))
            self.assertEqual(data["routing"].shape, (1, 3, 48, 8))
            self.assertEqual(data["Y"].shape, (1, 48, 128))
            self.assertTrue((data["Y"][0, :, :8] == 1).all())
            self.assertTrue((data["Y"][0, :, 8:] == 0).all())
            self.assertEqual(data["request_ids"].tolist(), [request["internal_request_id"]])


if __name__ == "__main__":
    unittest.main()
