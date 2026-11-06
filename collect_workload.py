#!/usr/bin/env python3
"""Sequential, resumable v2 collection. --dry-run never imports vLLM or torch.

Running without --dry-run loads models and requires separate GPU-run approval.
The original collector, dataset builder, and installed instrumentation are untouched.
"""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "prompts"))
from validate_workload import load_rows, load_tokenizer, sha256, validate, verify_freeze

SCHEMA = 1
CAPTURE_FILES = {
    "routing": "distributed/aux_output_connector/worker.py",
    "draft": "v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py",
    "request_api": "v1/engine/llm_engine.py",
    "request_ids": "v1/engine/input_processor.py",
    "output_ids": "v1/engine/output_processor.py",
}


class CollectionError(RuntimeError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def make_directory(path, *, exclusive=False):
    path = Path(path)
    if path.exists():
        require(not exclusive and path.is_dir() and not path.is_symlink(), f"Directory already exists/unsafe: {path}")
        return
    if not path.parent.exists():
        make_directory(path.parent)
    path.mkdir()
    sync_directory(path.parent)


def atomic_bytes(path, data, *, replace=False):
    """fsync then publish atomically. Exclusive publication never replaces data."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("xb") as output:
        output.write(data)
        output.flush()
        os.fsync(output.fileno())
    if replace:
        os.replace(temporary, path)
    else:
        os.link(temporary, path)  # Fails if destination exists, unlike os.rename.
        temporary.unlink()
    sync_directory(path.parent)


def write_json(path, value, *, replace=False):
    atomic_bytes(path, encoded(value), replace=replace)


def sealed(payload):
    return {"payload": payload, "sha256": digest(encoded(payload))}


def read_sealed(path):
    try:
        document = json.loads(Path(path).read_text())
        if set(document) != {"payload", "sha256"} or digest(encoded(document["payload"])) != document["sha256"]:
            raise ValueError("checksum mismatch")
        return document["payload"]
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise CollectionError(f"Invalid checkpoint/completion {path}: {exc}") from exc


def require(condition, message):
    if not condition:
        raise CollectionError(message)


@contextmanager
def run_lock(run_dir):
    with (run_dir / ".collector.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise CollectionError("Another collector holds this run's lock") from exc
        yield


def software_versions():
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ["vllm", "torch", "numpy", "tokenizers", "transformers", "safetensors"]:
        versions[name] = importlib.metadata.version(name)
    return versions


def model_identity(directory):
    directory = Path(directory).resolve()
    require(directory.is_dir(), f"Missing local model directory: {directory}")
    config = directory / "config.json"
    require(config.is_file(), f"Missing model config: {config}")
    metadata = {p.name: sha256(p) for p in directory.iterdir()
                if p.is_file() and p.suffix == ".json"}
    # Do not read tens of GB of weights for a CPU-only preflight.
    weights = {p.name: {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
               for p in sorted(directory.glob("*.safetensors"))}
    require(bool(weights), f"No local safetensors files in {directory}")
    return {"identifier": str(directory), "metadata_sha256": metadata,
            "weight_file_stats": weights,
            "weight_identity_limitation": "File sizes and mtimes only; weight contents are not hashed"}


def inference_settings(seed):
    return {"engine": {
        "model": str(ROOT / "models/qwen3-target"), "trust_remote_code": True,
        "tensor_parallel_size": 1, "enforce_eager": True, "dtype": "bfloat16",
        "cpu_offload_gb": 30, "aux_output_config": {"enable_return_routed_experts": True},
        "disable_log_stats": False, "gpu_memory_utilization": .85,
        "max_model_len": 2048, "max_num_seqs": 1, "max_num_batched_tokens": 2048,
        "enable_prefix_caching": True, "enable_chunked_prefill": True,
        "generation_config": "vllm", "seed": seed,
        "speculative_config": {"method": "eagle3", "model": str(ROOT / "models/eagle3-draft"),
                               "num_speculative_tokens": 2}},
        "sampling": {"temperature": 0, "top_p": 1., "top_k": -1, "n": 1, "seed": seed},
        "input_format": "local tokenizer IDs; add_special_tokens=False; no template/truncation",
        "request_policy": "one outstanding request; retry from beginning; reset prefix cache before each request",
        "trace_policy": "fixed per-process capture root; exact returned internal ID; copied per attempt",
        "completion_policy": "finished output, checked full prefill, both trace streams, at least one full verification"}


def preflight(workload, seed, provenance=None):
    workload = Path(workload).resolve()
    extended = workload != ROOT / "prompts/workload_v2.jsonl"
    freeze = Path(provenance).resolve() if extended and provenance else ROOT / "prompts/workload_v2.provenance.json"
    require(not verify_freeze(freeze), "Frozen workload provenance checks failed")
    frozen = json.loads(freeze.read_text())
    if not extended:
        require(sha256(workload) == frozen["sha256"]["prompts/workload_v2.jsonl"], "Workload checksum mismatch")
    tokenizer_path = ROOT / "models/qwen3-target/tokenizer.json"
    tokenizer = load_tokenizer(tokenizer_path)
    if extended:
        from collection_safety import validate_extension
        rows, frozen, report = validate_extension(workload, provenance, tokenizer)
    else:
        rows = load_rows(workload)
        report = validate(rows, tokenizer)
    require(not report["errors"], f"Invalid workload: {report['errors']}")
    distribution = importlib.metadata.distribution("vllm")
    require(distribution.version == "0.32.0", "Only the audited vLLM 0.32.0 API is supported")
    installed = Path(distribution.locate_file("vllm"))
    capture = {name: {"path": str(installed / name_in_package),
                      "sha256": sha256(installed / name_in_package)}
               for name, name_in_package in CAPTURE_FILES.items()}
    for name, marker in [("routing", "# CS2430: Save raw per-step routing"),
                         ("draft", "# CS2430_DRAFT_CAPTURE: save one record per proposal.")]:
        text = Path(capture[name]["path"]).read_text()
        require(marker in text and "CS2430_TRACE_DIR" in text, f"Missing capture hook: {name}")
    code = {name: sha256(ROOT / name) for name in [
        "collect_workload.py", "prompts/validate_workload.py", "build_dataset_v2.py",
        "patches/worker.patch", "patches/speculator.patch"]}
    if extended:
        code["collection_safety.py"] = sha256(ROOT / "collection_safety.py")
    git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                              capture_output=True, check=True).stdout.strip()
    relevant_environment = {k: v for k, v in sorted(os.environ.items()) if
                            (k.startswith(("VLLM_", "CUDA_", "NVIDIA_", "OMP_", "MKL_"))
                             or k in {"PYTHONHASHSEED", "TOKENIZERS_PARALLELISM", "CUBLAS_WORKSPACE_CONFIG"})
                            and not any(secret in k for secret in ["API_KEY", "SECRET", "PASSWORD", "ACCESS_TOKEN"])}
    config = {"schema": SCHEMA, "workload": {"path": str(workload), "sha256": sha256(workload),
              "freeze_sha256": sha256(freeze), "count": len(rows)},
              "models": {"target": model_identity(ROOT / "models/qwen3-target"),
                         "draft": model_identity(ROOT / "models/eagle3-draft")},
              "settings": inference_settings(seed), "software": software_versions(),
              "environment": relevant_environment, "code_sha256": code, "instrumentation": capture,
              "git_head": git_head}
    return rows, tokenizer, config, report["warnings"]


def trace_paths(capture):
    return {p for sub in ["draft_traces", "raw_routing"] for p in (capture / sub).glob("*.npz")}


def inspect_traces(paths, internal_id, prompt_tokens):
    """Structural and token validation; no claim of a shared causal event ID."""
    import numpy as np
    drafts, routes = {}, {}
    for path in sorted(paths):
        prefix = "draft_" if path.parent.name == "draft_traces" else "step_"
        require(re.fullmatch(prefix + r"[a-f0-9]{32}\.npz", path.name), f"Unexpected trace filename: {path}")
        with np.load(path, allow_pickle=False) as trace:
            ids = trace["request_ids"]
            starts = trace["token_starts"]
            require(ids.shape == starts.shape == (1,), f"Concurrent/padded request metadata in {path}")
            require(str(ids[0]) == internal_id, f"Unexpected request ID in {path}: {ids.tolist()}")
            require(np.issubdtype(starts.dtype, np.integer) and starts[0] >= 0, f"Invalid position: {path}")
            position = int(starts[0])
            records = drafts if prefix == "draft_" else routes
            require(position not in records, f"Duplicate trace position: {path}")
            if prefix == "draft_":
                features, tokens = trace["features"], trace["draft_tokens"]
                require(features.shape == (1, 2, 2048) and np.isfinite(features).all(), f"Invalid features: {path}")
                require(tokens.shape == (1, 2) and np.issubdtype(tokens.dtype, np.integer)
                        and (tokens >= 0).all(), f"Invalid draft tokens: {path}")
                records[position] = tokens[0].copy()
            else:
                routing, tokens, loc = trace["routing"], trace["input_ids"], trace["query_start_loc"]
                require(tokens.ndim == 1 and len(tokens) > 0 and np.issubdtype(tokens.dtype, np.integer),
                        f"Invalid input IDs: {path}")
                require(loc.shape == (2,) and np.array_equal(loc, [0, len(tokens)]), f"Invalid row offsets: {path}")
                require(routing.shape == (len(tokens), 48, 8) and np.issubdtype(routing.dtype, np.integer)
                        and ((routing >= 0) & (routing < 128)).all(), f"Invalid routing: {path}")
                records[position] = tokens.copy()
    require(drafts and routes, "Both draft and routing trace streams are required")
    require(drafts.keys() == routes.keys(), "Draft/target execution positions differ; incomplete capture")
    positions = sorted(routes)
    require(positions[0] == 0 and np.array_equal(routes[0], prompt_tokens),
            "Prefill tokens differ from submitted input; caching/chunking/tokenization changed")
    matched, partial = 0, 0
    for previous, current in zip(positions, positions[1:]):
        tokens = routes[current]
        require(1 <= len(tokens) <= 3, "Unexpected verification length")
        require(np.array_equal(drafts[previous][:len(tokens) - 1], tokens[1:]), "Draft/target token mismatch")
        if previous == 0:
            require(current == len(prompt_tokens), "Unexpected position following prefill")
        else:
            require(1 <= current - previous <= len(routes[previous]), "Unexpected position gap")
        matched += len(tokens) == 3
        partial += len(tokens) != 3
    require(matched > 0, "No full verification passes; needs review, not a validated completion")
    return {"draft_traces": len(drafts), "routing_traces": len(routes),
            "full_verifications": matched, "partial_verifications": partial,
            "terminal_unverified_proposals": 1,
            "limitation": "No shared execution sequence ID exists in current instrumentation"}


def safe_file(root, relative):
    path = root / relative
    require(not Path(relative).is_absolute() and ".." not in Path(relative).parts,
            f"Unsafe inventory path: {relative}")
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root.resolve()),
            f"Missing or unsafe file: {relative}")
    return path


class Run:
    def __init__(self, directory, rows, config, *, resume=False):
        self.directory, self.rows, self.config = Path(directory).resolve(), rows, config
        self.by_id = {r["id"]: r for r in rows}
        require(len(self.by_id) == len(rows), "Duplicate prompt IDs")
        self.completed, self.invalid = {}, []
        manifest_path = self.directory / "manifest.json"
        if resume:
            require(manifest_path.is_file(), "Resume requires an existing immutable manifest")
            self.manifest = read_sealed(manifest_path)
            require(self.manifest.get("schema") == SCHEMA, "Incompatible manifest schema")
            require(self.manifest["configuration"] == config, "Incompatible resume configuration/provenance")
            require(sha256(self.directory / "workload.jsonl") == config["workload"]["sha256"],
                    "Run workload snapshot was modified")
        else:
            require(not self.directory.exists(), "Run directory already exists; use --resume or a new directory")
            snapshot = Path(config["workload"]["path"]).read_bytes()
            require(digest(snapshot) == config["workload"]["sha256"], "Workload changed after preflight")
            require([json.loads(line) for line in snapshot.decode("utf-8").splitlines()] == rows,
                    "Submitted records differ from workload snapshot")
            make_directory(self.directory, exclusive=True)
            self.manifest = {"schema": SCHEMA, "run_id": uuid.uuid4().hex,
                             "created_at": now(), "configuration": config}
            atomic_bytes(self.directory / "workload.jsonl", snapshot)
            write_json(manifest_path, sealed(self.manifest))
        self.manifest_sha256 = sha256(manifest_path)

    def recover(self, tokenizer):
        self.completed, self.invalid = {}, []
        checkpoint = self.directory / "checkpoint.json"
        invalid_markers = set()
        if checkpoint.exists():
            saved = read_sealed(checkpoint)
            require(saved.get("schema") == SCHEMA and saved.get("manifest_sha256") == self.manifest_sha256
                    and isinstance(saved.get("completed"), dict), "Checkpoint belongs to a different run/schema")
            require(set(saved["completed"]) <= self.by_id.keys(), "Unknown prompt IDs in checkpoint")
            for prompt_id, pointer in saved["completed"].items():
                require(isinstance(pointer, dict) and set(pointer) == {"path", "sha256"}, "Invalid checkpoint pointer")
                relative = pointer["path"]
                require(isinstance(relative, str) and re.fullmatch(
                    re.escape(f"attempts/{prompt_id}/") + r"[a-f0-9]{32}/complete\.json", relative),
                    "Checkpoint prompt/attempt path mismatch")
                path = self.directory / relative
                # A damaged completion is retried, never silently skipped.
                if not path.is_file() or sha256(path) != pointer["sha256"]:
                    self.invalid.append({"path": relative, "error": "Checkpoint completion missing/hash mismatch"})
                    invalid_markers.add(path)
        for prompt_id, row in self.by_id.items():
            for marker in sorted((self.directory / "attempts" / prompt_id).glob("*/complete.json")):
                if marker in invalid_markers:
                    continue
                try:
                    self.validate_completion(marker, row, tokenizer)
                except (CollectionError, OSError, ValueError, KeyError, TypeError) as exc:
                    self.invalid.append({"path": str(marker.relative_to(self.directory)), "error": str(exc)})
                    continue
                require(prompt_id not in self.completed, f"Multiple valid completed attempts for {prompt_id}; review required")
                self.completed[prompt_id] = {"path": str(marker.relative_to(self.directory)), "sha256": sha256(marker)}
        return self.completed

    def validate_completion(self, marker, row, tokenizer):
        completion = read_sealed(marker)
        attempt_dir = marker.parent
        require(completion["manifest_sha256"] == self.manifest_sha256, "Completion manifest mismatch")
        for name, expected in completion["metadata_sha256"].items():
            require(name in {"attempt.json", "request.json", "result.json"}, "Unexpected completion metadata")
            require(sha256(safe_file(attempt_dir, name)) == expected, f"Metadata checksum mismatch: {name}")
        require(set(completion["metadata_sha256"]) == {"attempt.json", "request.json", "result.json"},
                "Incomplete completion metadata")
        attempt = json.loads((attempt_dir / "attempt.json").read_text())
        request = json.loads((attempt_dir / "request.json").read_text())
        result = json.loads((attempt_dir / "result.json").read_text())
        require(attempt["prompt"] == row and attempt["attempt_id"] == attempt_dir.name
                and attempt_dir.parent.name == row["id"]
                and attempt["manifest_sha256"] == self.manifest_sha256, "Attempt identity mismatch")
        require(request["external_request_id"] == attempt["external_request_id"]
                and request["internal_request_id"] == result["internal_request_id"]
                and request["attempt_id"] == attempt["attempt_id"]
                and result["external_request_id"] == attempt["external_request_id"], "Request mapping mismatch")
        validate_result(result, row)
        paths = []
        for entry in completion["trace_inventory"]:
            path = safe_file(attempt_dir, entry["path"])
            require(path.stat().st_size == entry["bytes"] and sha256(path) == entry["sha256"], "Trace checksum mismatch")
            source = safe_file(self.directory, entry["source"])
            expected_source = (self.directory / "sessions" / attempt["session_id"] / "capture"
                               / path.parent.name / path.name)
            require(source == expected_source, "Trace source session/attempt mismatch")
            require(sha256(source) == entry["sha256"], "Captured source checksum mismatch")
            paths.append(path)
        require(len(paths) == len(set(paths)), "Duplicate trace inventory entry")
        require(set(paths) == trace_paths(attempt_dir), "Trace inventory differs from attempt files")
        tokens = tokenizer.encode(row["prompt"], add_special_tokens=False).ids
        require(result["prompt_token_ids"] == tokens, "Recorded input token mismatch")
        inspection = inspect_traces(paths, request["internal_request_id"], tokens)
        require(inspection == completion["trace_validation"], "Trace validation report mismatch")

    def checkpoint(self):
        write_json(self.directory / "checkpoint.json", sealed({"schema": SCHEMA,
                   "manifest_sha256": self.manifest_sha256, "completed": self.completed}), replace=True)

    def new_session(self):
        session_id = uuid.uuid4().hex
        directory = self.directory / "sessions" / session_id
        make_directory(directory, exclusive=True)
        capture = directory / "capture"
        make_directory(capture, exclusive=True)
        write_json(directory / "session.json", {"session_id": session_id, "started_at": now(),
                   "pid": os.getpid(), "manifest_sha256": self.manifest_sha256,
                   "capture_dir": str(capture)})
        return session_id, directory, capture


def validate_result(result, row):
    require(result["finished"] is True and result["finish_reason"] in {"stop", "length"}, "Request did not finish normally")
    require(isinstance(result["text"], str) and isinstance(result["token_ids"], list)
            and all(type(t) is int and t >= 0 for t in result["token_ids"])
            and len(result["token_ids"]) <= row["max_tokens"], "Invalid generated output/budget")
    require(result["elapsed_seconds"] >= 0, "Invalid request timing")


def collect_one(run, row, session_id, capture, seen, backend, tokenizer):
    attempt_id = uuid.uuid4().hex
    directory = run.directory / "attempts" / row["id"] / attempt_id
    make_directory(directory, exclusive=True)
    external = f"cs2430-{run.manifest['run_id']}-{attempt_id}"
    started = time.monotonic()
    attempt = {"attempt_id": attempt_id, "session_id": session_id, "started_at": now(),
               "manifest_sha256": run.manifest_sha256, "prompt": row, "external_request_id": external}
    # Persist the complete intent BEFORE any request is submitted.
    write_json(directory / "attempt.json", attempt)
    try:
        tokens = tokenizer.encode(row["prompt"], add_special_tokens=False).ids
        internal = backend.submit(external, tokens, row["max_tokens"])
        require(isinstance(internal, str) and internal, "vLLM did not return an internal request ID")
        write_json(directory / "request.json", {"external_request_id": external, "internal_request_id": internal,
                   "recorded_at": now(), "attempt_id": attempt_id})
        output = backend.finish(external)
        result = {**output, "internal_request_id": internal, "external_request_id": external,
                  "started_at": attempt["started_at"], "finished_at": now(),
                  "elapsed_seconds": time.monotonic() - started}
        # Retain finished output even when subsequent trace validation fails.
        write_json(directory / "result.json", result)
        validate_result(result, row)
        require(result["prompt_token_ids"] == tokens, "vLLM input token IDs differ from workload")
        backend.barrier(capture)
        sources = trace_paths(capture) - seen
        inspection = inspect_traces(sources, internal, tokens)
        inventory = []
        for source in sorted(sources):
            data = source.read_bytes()
            destination = directory / source.parent.name / source.name
            make_directory(destination.parent)
            atomic_bytes(destination, data)
            inventory.append({"path": str(destination.relative_to(directory)),
                              "source": str(source.relative_to(run.directory)),
                              "sha256": digest(data), "bytes": len(data)})
        completion = {"manifest_sha256": run.manifest_sha256, "completed_at": now(),
                      "metadata_sha256": {name: sha256(directory / name)
                                          for name in ["attempt.json", "request.json", "result.json"]},
                      "trace_inventory": inventory, "trace_validation": inspection}
        marker = directory / "complete.json"
        write_json(marker, sealed(completion))
        run.validate_completion(marker, row, tokenizer)
        run.completed[row["id"]] = {"path": str(marker.relative_to(run.directory)), "sha256": sha256(marker)}
        run.checkpoint()
        seen.update(sources)
        return directory
    except BaseException as exc:
        # SIGKILL cannot be caught: the durable intent and raw session files remain.
        error = {"attempt_id": attempt_id, "recorded_at": now(), "elapsed_seconds": time.monotonic() - started,
                 "type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc(),
                 "capture_files": [{"path": str(p.relative_to(run.directory)), "bytes": p.stat().st_size}
                                   for p in sorted(trace_paths(capture) - seen)]}
        write_json(directory / "error.json", error)
        raise  # Stop this engine after any failure; retries use a fresh process/session.


class VLLMBackend:
    """Audited 0.32.0 adapter; constructed exactly once per collection process."""
    def __init__(self, settings):
        from vllm import LLM, SamplingParams
        self.sampling_class = SamplingParams
        self.settings = settings
        self.llm = LLM(**settings["engine"])
        self.engine = self.llm.llm_engine

    def submit(self, external_id, token_ids, budget):
        require(not self.engine.has_unfinished_requests(), "An earlier request is still active")
        require(self.engine.reset_prefix_cache(), "Could not reset prefix cache before request")
        params = self.sampling_class(**self.settings["sampling"], max_tokens=budget)
        return self.engine.add_request(external_id, {"prompt_token_ids": token_ids}, params)

    def finish(self, external_id):
        final = None
        while self.engine.has_unfinished_requests():
            if getattr(self, "guard", None): self.guard.check(in_request=True)
            for output in self.engine.step():
                require(output.request_id == external_id, "Unexpected external request output ID")
                if output.finished:
                    require(final is None and len(output.outputs) == 1, "Duplicate/fanout final output")
                    require(getattr(output, "error", None) is None, "vLLM request error")
                    completion = output.outputs[0]
                    final = {"finished": output.finished, "text": completion.text,
                             "token_ids": list(completion.token_ids), "finish_reason": completion.finish_reason,
                             "stop_reason": completion.stop_reason, "prompt_token_ids": list(output.prompt_token_ids)}
        require(final is not None, "No finished output from vLLM")
        return final

    def barrier(self, capture):
        require(os.environ.get("CS2430_TRACE_DIR") == str(capture), "Parent capture root changed")
        # Named RPC avoids enabling pickle fallback for callable serialization.
        # Worker capture-path correctness is checked from actual trace files.
        self.llm.collective_rpc("check_health", timeout=60)

    def close(self):
        self.engine.engine_core.shutdown(timeout=60)


def execute(run, rows, tokenizer, factory=VLLMBackend, guard=None):
    if not rows:
        return
    session_id, session_dir, capture = run.new_session()
    previous = os.environ.get("CS2430_TRACE_DIR")
    os.environ["CS2430_TRACE_DIR"] = str(capture)
    backend = None
    started = time.monotonic()
    try:
        if guard: guard.check()
        backend = factory(run.config["settings"])
        if guard: backend.guard = guard
        backend.barrier(capture)
        write_json(session_dir / "engine_ready.json", {"ready_at": now(),
                   "startup_seconds": time.monotonic() - started})
        seen = trace_paths(capture)
        write_json(session_dir / "startup_inventory.json", {"unassigned_files": [
            {"path": str(p.relative_to(run.directory)), "sha256": sha256(p)} for p in sorted(seen)]})
        durations = []
        for index, row in enumerate(rows, 1):
            if guard:
                estimate = max(90., (sum(durations)/len(durations))*1.25) if durations else 120.
                guard.check(minimum_seconds=estimate)
                attempts = list((run.directory / "attempts" / row["id"]).glob("*/attempt.json"))
                if len(attempts) >= guard.data["max_attempts_per_prompt"]:
                    print(f"Skipping exhausted attempts: {row['id']}", flush=True)
                    continue
            request_started = time.monotonic()
            print(f"Collecting {index}/{len(rows)}: {row['id']}", flush=True)
            collect_one(run, row, session_id, capture, seen, backend, tokenizer)
            durations.append(time.monotonic() - request_started)
            print(json.dumps({"completed": len(run.completed), "request_seconds": durations[-1], "mean_request_seconds": sum(durations)/len(durations), "time_utc": now()}), flush=True)
        write_json(session_dir / "finished.json", {"finished_at": now(), "requests": len(rows),
                   "elapsed_seconds": time.monotonic() - started})
    except BaseException as exc:
        write_json(session_dir / "error.json", {"recorded_at": now(), "type": type(exc).__name__,
                   "message": str(exc), "traceback": traceback.format_exc()})
        raise
    finally:
        try:
            if backend is not None:
                backend.close()
        finally:
            if previous is None:
                os.environ.pop("CS2430_TRACE_DIR", None)
            else:
                os.environ["CS2430_TRACE_DIR"] = previous


def scope_rows(rows, prompt_ids):
    """Keep frozen manifest order and reject ambiguous or misspelled selections."""
    if prompt_ids is None:
        return rows
    require(len(prompt_ids) == len(set(prompt_ids)), "Duplicate --prompt-ids")
    unknown = set(prompt_ids) - {row["id"] for row in rows}
    require(not unknown, f"Unknown --prompt-ids: {sorted(unknown)}")
    selected = set(prompt_ids)
    return [row for row in rows if row["id"] in selected]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--workload", type=Path, default=ROOT / "prompts/workload_v2.jsonl")
    parser.add_argument("--provenance", type=Path)
    parser.add_argument("--budget", type=Path, help="Immutable UTC deadlines and disk/attempt limits")
    parser.add_argument("--dry-run", action="store_true", help="Read-only preflight; no engine or run files")
    parser.add_argument("--limit", type=int, help="Maximum pending prompts attempted in this invocation")
    parser.add_argument("--prompt-ids", nargs="+", help="Restrict this run to these frozen IDs; repeat on resume")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=2430)
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be nonnegative")
    if not 0 <= args.seed < 2 ** 32:
        parser.error("--seed must be between 0 and 2**32-1")
    directory = (args.run_dir or Path(os.environ.get("CS2430_TRACE_DIR", ROOT / "experiments/workload_v2"))).resolve()
    try:
        rows, tokenizer, config, warnings = preflight(args.workload, args.seed, args.provenance) if args.provenance else preflight(args.workload, args.seed)
        guard = None
        if args.budget:
            from collection_safety import BudgetGuard
            require(os.environ.get("VPR_TRACE_EXECUTION", "0") == "0", "Execution tracing must be disabled")
            guard = BudgetGuard(args.budget, directory)
            guard.check()
            config["collection_budget"] = {"path": str(args.budget.resolve()), "sha256": sha256(args.budget)}
        scoped = scope_rows(rows, args.prompt_ids)
        if args.prompt_ids is not None:
            config["selection"] = {"prompt_ids": [row["id"] for row in scoped]}
        if args.dry_run:
            completed, invalid = {}, []
            if args.resume:
                run = Run(directory, rows, config, resume=True)
                completed = run.recover(tokenizer)
                invalid = run.invalid
            else:
                require(not directory.exists(), "Run directory already exists; use --resume or a new directory")
            pending = [r for r in scoped if r["id"] not in completed]
            selected = pending if args.limit is None else pending[:args.limit]
            print(json.dumps({"dry_run": True, "run_dir": str(directory), "configuration": config,
                              "validated_completed": len(completed), "pending": len(pending),
                              "scope_size": len(scoped),
                              "selected_ids": [r["id"] for r in selected], "invalid_completions": invalid,
                              "workload_warnings": warnings}, indent=2, sort_keys=True))
            return 0
        run = Run(directory, rows, config, resume=args.resume)
        with run_lock(directory):
            run.recover(tokenizer)
            run.checkpoint()
            pending = [r for r in scoped if r["id"] not in run.completed]
            selected = pending if args.limit is None else pending[:args.limit]
            for warning in run.invalid:
                print("Retrying invalid completion:", warning, file=sys.stderr)
            if guard: guard.install_signals()
            execute(run, selected, tokenizer, guard=guard) if guard else execute(run, selected, tokenizer)
        return 0
    except __import__("collection_safety").StopCollection as exc:
        print(f"Collection stopped safely: {exc}", flush=True)
        return 0
    except (CollectionError, OSError, ValueError, KeyError) as exc:
        print(f"Collection refused/failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
