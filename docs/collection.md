# Resumable v2 collection

`collect_workload.py` collects draft and routing traces for a frozen workload. GPU
execution requires explicit approval. Initial development and regression tests
were CPU-only; an approved three-prompt GPU pilot is summarized below. Start with
a read-only CPU preflight:

```bash
.venv/bin/python -B collect_workload.py \
  --run-dir experiments/workload_v2_pilot --dry-run --limit 3
```

The dry run reads local manifests, tokenizer/config JSON, package metadata, model
file sizes/mtimes, and installed capture source files. It never imports vLLM or
torch, reads weight tensors, creates a run directory, or writes a checkpoint.
It reports all workload warnings rather than certifying semantic independence.

After separate approval, omit `--dry-run` to collect the selected requests. An
interrupted run can be inspected without execution:

```bash
.venv/bin/python -B collect_workload.py \
  --run-dir experiments/workload_v2_pilot --resume --dry-run --limit 3
```

`--limit` caps pending prompts attempted in this invocation, in manifest order.
`--prompt-ids ID [ID ...]` restricts the run to explicit IDs from the frozen
workload, still in manifest order. Duplicate or unknown IDs are refused. This
scope is immutable and must be repeated on resume; omitting or changing it is
incompatible. This permits a bounded pilot including a long-context record
without changing the workload or permitting accidental expansion to 500 prompts.
The limit is not part of run compatibility, so a run without an explicit ID scope
can later resume the same 500-prompt run. `--limit 0` selects no requests and never initializes an
engine; without `--dry-run`, it still creates or updates run metadata. Without
`--resume`, any existing run directory is refused, including an empty directory.
Without `--run-dir`, an existing `CS2430_TRACE_DIR` value is used as the run root,
or otherwise `experiments/workload_v2` is used. The effective worker capture root
is always a unique session below that root. Explicit `--run-dir` takes priority.

## Recorded configuration and methodology

The sealed, exclusively published `manifest.json` records the complete workload
checksum and frozen-provenance checksum; code, patch and installed capture/API
source hashes; Git HEAD; package/Python/platform versions; relevant environment
settings (excluding credential variables); model paths and metadata hashes;
model shard sizes/mtimes; and engine/sampling settings. The workload is copied
byte-for-byte into the run. Model shard contents are **not** hashed, so unchanged
size/mtime is not a cryptographic guarantee of weight identity. Driver/runtime
and physical GPU behavior still require runtime verification.

The collector only supports the audited vLLM 0.32.0 API and the frozen v2 workload.
`--seed` defaults to 2430 and is passed explicitly to engine and sampling params.
UUIDs identify attempts and are not experimental random seeds. The engine is
created once, only when there is pending work. A prompt is submitted as local
tokenizer IDs with no special tokens or chat template, and uses its manifest
`max_tokens`. Output is greedy (`temperature=0`), with one completion and
`max_num_seqs=1`. Model loading is local; no weight downloads are requested.

Changes relative to the old collector are explicit:

- Prefix caching is enabled because vLLM's auxiliary routing connector requires
  it. The cache is explicitly reset before every request, and a failed reset
  refuses submission, preserving independence across requests and restarts.
- Chunked prefill remains enabled, as required by this model's supported path.
  The 2,048-token batch budget exceeds every v2 prompt length. Trace validation
  still requires one complete prefill segment and refuses unexpected chunking.
- `generation_config="vllm"` avoids implicit model-generation defaults; top-p,
  top-k, seed, temperature, and per-record output budgets are explicit.
- The original eager execution, BF16, single GPU, 30-GB CPU offload, 0.85 GPU
  memory utilization, two draft tokens, and expert-routing return remain enabled.

These policies improve request independence but do not establish bitwise GPU
reproducibility across scheduling, kernels, drivers, or hardware.

## Trace identity and attempt isolation

The installed hooks read `CS2430_TRACE_DIR` inside worker processes on every
capture. Changing the parent's environment between requests cannot reliably
change workers' environments. The collector therefore sets one unique capture
root **before** initializing its engine and keeps it fixed throughout that process.
A named `check_health` worker RPC runs at startup and after each request and
waits behind synchronous worker execution. Callable RPCs are not used because
this installation disables pickle fallback. The parent path is checked directly;
the worker capture path is verified from the presence and IDs of actual trace
files, rather than an environment-query callback. This uses an existing vLLM
control API; it does not patch workers or mutate their environments.

Before submission, `attempt.json` durably records the full original workload
record, prompt ID, unique caller-supplied request ID, session, and attempt. The
audited `llm_engine.add_request()` returns the internal request ID used in traces;
`request.json` saves that exact value before the collector starts consuming steps.
The internal ID may have vLLM's random suffix. Output IDs are checked against the
external ID; trace IDs are checked against the returned internal ID. The collector
does not guess a request ID from filenames, numeric counters, timestamps, or the
order in which unrelated requests finish.

The engine process may begin work before `add_request()` returns. If the parent
dies before saving `request.json`, the external intent still exists, but the
internal mapping may be unknown. That attempt is **incomplete**, its raw session
traces are preserved, and it is retried with a fresh ID in a new session. No
unmapped attempt is promoted to a completion.

Only one request is outstanding. After final output and the worker RPC, all new
session trace files must belong to that request's exact internal ID. Unexpected
IDs or malformed files fail the attempt and stop the engine. Startup trace files
are inventoried separately as unassigned and never attributed to a prompt.
Validated files are copied byte-for-byte into the attempt directory, with checksums
and links back to their original session paths. Both copies are retained; budget
disk space for approximately twice the captured trace bytes. New attempts never
reuse an old capture root or overwrite an earlier attempt.

```text
run/
  manifest.json                 # immutable, checksummed payload
  workload.jsonl                # immutable workload snapshot
  checkpoint.json               # atomic, checksummed index
  sessions/<session-id>/
    session.json
    engine_ready.json
    startup_inventory.json
    capture/{draft_traces,raw_routing}/*.npz
    finished.json or error.json
  attempts/<prompt-id>/<attempt-id>/
    attempt.json
    request.json                # absent if interrupted before mapping persisted
    result.json                 # generated text/IDs, finish/stop reason, timing
    {draft_traces,raw_routing}/*.npz
    complete.json               # sealed metadata and trace inventory
    error.json                  # retained on caught failure
```

This nested organization is not an aggregated input for `build_dataset_v2.py`.
Its existing `--run-dir` can inspect an individual completed attempt directory.
Future dataset construction must select validated completed attempts and join
their prompt metadata; it must not recursively pool all session/retry traces.
The existing builder still discards prompt splits, so it is not yet the final
500-prompt training pipeline.

## Completion and recovery contract

All JSON artifacts and archived traces are written to a unique temporary file,
flushed with `fsync`, and published atomically. Immutable files use exclusive
publication; only `checkpoint.json` is replaced. Newly created directory entries
are also synced. A nonblocking advisory lock prevents two cooperative collectors
from writing the same run. This assumes a local Linux filesystem with normal
POSIX link/replace/fsync semantics, not object storage or an untested network mount.

A completion requires normal finished output, output within the prompt's budget,
the exact submitted prefill tokens, both capture streams, one request per trace,
expected tensor shapes and finite features, valid expert IDs, unique positions,
matching draft/target position sets, legal position increments, and candidate-token
agreement. It currently requires at least one full three-row verification pass.
Very short/EOS-only responses or alternative valid capture layouts fail for
review rather than being silently accepted. Partial verification counts and the
final unused proposal are recorded. No generation-quality metric is asserted.

Completion metadata seals hashes of the attempt, request mapping, result, and
every trace. Resume checks the manifest and workload snapshot, validates the
checkpoint envelope, then rereads metadata and trace contents. It skips only
completed requests passing these checks. An invalid completed artifact is preserved
and retried. A corrupt checkpoint is refused without replacing it. Resume also
discovers a valid completion published just before an interrupted checkpoint
update. Multiple valid completed attempts for a prompt are refused for review.

Configuration, code, instrumentation, model-stat, software, or relevant environment
changes cause incompatible resumes to be refused. This is deliberately strict;
start a new run to change methodology. Interrupted metadata bootstrap before an
immutable manifest exists is refused; preserve that directory and choose a new
run root. The collector does not delete checkpoints or repair corrupt evidence
in place. On any request failure it stops, retains metadata and traces, and closes
its engine; a retry requires another invocation. Abrupt termination (for example,
SIGKILL or default SIGTERM handling) cannot record an error message, but
pre-submission intent and any raw traces remain.

## Verified on CPU versus pending GPU verification

```bash
.venv/bin/python -B -m unittest discover -s tests -p 'test_*.py' -v
```

Synthetic-trace tests exercise durable intent before submission, internal-ID
mapping, one-engine reuse, interruption before/after mapping, new-session retries,
wrong-ID rejection, corrupt output/trace rejection, duplicate prompt IDs,
incompatible configurations, locking, exclusive writes, missing completion markers,
checkpoint checksum corruption, failed atomic replacement, and completion recovery
after a checkpoint failure. An additional subprocess test exits immediately with
`os._exit` during a synthetic request and verifies recovery without an error
handler running. Subprocess dry runs verify no `torch`/`vllm` import or run-directory
creation. Workload v1/v2 preservation tests remain in place.

A separately approved small GPU pilot is still required to verify the actual
engine adapter, worker RPC ordering, internal/output request IDs, trace availability
after final output, prefill layout with the explicit cache/scheduler settings,
long-context traces, and interrupted/resumed operation. The current capture hooks
have no shared event sequence ID, completion marker, or independent expected-step
counter. Thus exact request association is checked, but missing paired execution
records cannot be ruled out solely from the existing trace schema. Structural and
token matching must not be described as proof of causal event completeness.
No installed instrumentation was changed to hide this limitation.

If a pilot is approved, a three-request run followed by a separate resume can
check association and preservation; include an explicitly selected long-context
case in an appropriately scoped follow-up (the first three manifest rows are not
long-context cases). The prior ten-request collector took about 15m38s; a small
pilot may take several minutes plus startup, with longer prompts adding prefill
work. Exact runtime and cost remain unmeasured for this collector; cost is actual
instance-hours times the instance rate. Expected outputs are the run metadata,
generated responses, raw and archived traces, and validation/completion records.
The three selected prompts were subsequently approved for the pilot. The initial
configuration failed before model loading because the auxiliary connector requires
prefix caching. That failed run remains preserved; the corrected run enables
prefix caching with per-request resets and enables the supported chunked-prefill
path. No installed instrumentation changes were needed.
The next initialization exposed the disabled callable-RPC serialization path;
that run is also preserved. The collector now uses the built-in named health RPC
without enabling insecure serialization.

The corrected pilot completed all three approved requests in
`experiments/pilot_v2_3prompts_fix2/`. CPU validation reproduced 217 aligned
verification passes: 68 for `gsm8k_000205`, 73 for `mbpp_000005`, and 76 for
`custom_long_021` (1,416 input tokens). The session took 195.99 seconds before
shutdown, including 70.86 seconds of startup; request times totaled 122.02 seconds.
Shutdown added approximately nine seconds. All responses reached the unchanged
128-token budget. Three final unverified proposals were excluded, one per request.
The resume dry run revalidated three completions with zero pending requests.
The GPU returned to zero memory use with no remaining compute processes.
See the run's `validation_report.json`, `resume_validation.json`, and per-attempt
`alignment_build.log` files. This pilot did not inject a live GPU interruption,
prove semantic workload independence, or remove the lack of shared execution IDs.
