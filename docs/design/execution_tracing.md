# Opt-in execution tracing

This is debugging instrumentation, not a performance experiment. Implementation
and validation used CPU only. No real-model tracing run has been performed.

## Scope and invocation

The supported runner uses the pinned fork through `.venv-residency`, one request,
one GPU, eager BF16 Qwen3-30B-A3B, fixed gamma **2**, 64 dynamic expert slots,
K=8, four-layer lookahead, and the existing default eviction policy. Unsupported
gamma/capacity and output limits fail before model construction. The default
output limit is eight tokens; generation is never extended to obtain a prediction.
The prompt is a raw completion prompt, not a chat-template request.

**Requires separate GPU approval. Do not execute as part of CPU validation:**

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 \
VPR_TRACE_EXECUTION=1 \
.venv-residency/bin/python -m residency.execution_trace_runner \
  --target models/qwen3-target \
  --draft models/eagle3-draft \
  --predictor experiments/residency_ridge_alpha10000_v1/draft_ridge.npz \
  --request-id vpr-debug-001 \
  --prompt 'The capital of France is' \
  --max-new-tokens 8 --gamma 2 --cache-slots 64 \
  --transfer-mode async --mode guided --record-text \
  --output-root experiments/execution_traces
```

The runner creates a new UTC timestamped directory and does not overwrite prior
results. Expect roughly 5–15 minutes including loading and diagnostic overhead;
cost is elapsed instance-hours × your instance rate. Startup may dominate. Heavy
snapshots can increase runtime substantially; this is an estimate, not a measured
trace runtime. Existing weights and dependencies must already be present. The
command neither downloads weights intentionally nor installs packages; local
paths should be verified before any authorized GPU execution.

Two principal outputs share the same event data:

- `execution_trace.jsonl`: versioned, globally sequenced, exhaustive captured
  events with full snapshots, stable producer/event/operation IDs and decoded
  token annotations where text recording was explicitly allowed.
- `execution_report.md`: overview → execution story → per-pass 48-layer index
  and complete rankings/routing → transfer/cache ledgers → findings/limitations.
  Event links resolve to a stable ID/source index. The full transfer ledger is
  expandable. No raw snapshot JSON is embedded in Markdown.

`producer-*.jsonl` shards preserve observations before merging. Keep these with
partial/failed captures; do not interpret a missing final report as successful
capture. `trace_report.finalize` refuses to overwrite a merged trace. A failed
request may leave only producer buffers until teardown; process crashes can lose
buffered records. Crash-durable live logging is not claimed.

## Controls, limits, and disabled behavior

`VPR_TRACE_EXECUTION` defaults to `0`. Generic source hooks activate only when a
collector exists and the selected request matches. `VPR_TRACE_REQUEST_ID` selects
one external ID; the normal eight-hex-character internal-ID suffix is recognized
without disabling vLLM's ID randomization. The identity event preserves both IDs.
`VPR_TRACE_DIRECTORY` is required with generic tracing enabled. Use the dedicated
runner to set these values and perform finalization safely.

`VPR_TRACE_RECORD_TEXT=0` redacts prompt text and prompt IDs. The dedicated public
prompt command explicitly enables text via `--record-text`. Generated IDs remain
in the trace; token decoding is done after the request, never in the worker hot
path. No credentials or general environment dump is recorded.

`VPR_TRACE_DEEP=1` / `--deep` additionally clones router weights on device and
reads them back after the response. This deliberately perturbs device work.
Default tracing reuses the routing IDs already copied to CPU by `execute_routed`.
It adds no feature or router-ID readbacks.

Generic collector defaults: 100,000 events, 256 MiB serialized bytes per producer,
16 target forwards (including prefill), and 20,000 CUDA timing brackets. The
runner uses 500,000 events and 2 GiB per producer because full 64-slot snapshots
at every reader/write/ownership transition are large. `--max-events` and
`--max-trace-mib` permit smaller caps; hard runner maxima are 1,000,000 events and
4 GiB per producer. This single-GPU topology normally has a frontend and engine
worker process; caps are per process, not a shared global allocation. Shards plus
merged JSONL duplicate disk usage, and Python parsing/report generation requires
additional host memory. Reserve several GiB of RAM/disk for an exhaustive run.

On a cap, inference continues unchanged, a terminal `trace.limit` declares the
capture incomplete, and further observations stop. Existing events are not
silently dropped or truncated. The CUDA bracket cap declares missing timing.
Increase bounds only deliberately if a first trace reports incomplete coverage.
No report can claim exhaustive execution beyond its capture endpoint.

Disable tracing in normal runs with:

```bash
export VPR_TRACE_EXECUTION=0
```

Do not use the dedicated trace runner to perform an ordinary run: it requires
explicit enablement. Existing runners keep their original settings. Disabled
hooks construct no event dictionaries, snapshots, arrays, CUDA events, or files;
small Python guards/wrappers remain. CPU tests compare outputs, exact routed
execution, selected victims/cache mappings, transfer order, and accounting with
the collector enabled and disabled. GPU equivalence is not established by those
CPU tests and needs a separately approved paired correctness check.

## Actual boundaries and correlation

The runner submits through `LLMEngine.add_request`, including the real renderer
and tokenizer. Core admission and scheduler-output creation are instrumented.
The V2 GPU runner executes the target, samples, drafts the next proposal, then
publishes Ridge features/scores for a later verification. Proposal identities
are carried through the scheduler's existing envelope and matched against actual
prepared tokens/positions. Tracing never changes that envelope or its matching.

Prefill-generated proposals can lack a usable identity and therefore produce no
normal Ridge publication. Reports prominently flag runs without a consumed
prediction. A generated or published prediction is not automatically consumed;
unused and discarded predictions are recorded separately.

Draft operation ancestry links token observations/feature captures to the later
proposal publication. Each target forward gets an ID derived from the actual
internal request ID and forward ordinal. In this supported single-request,
synchronous topology, scheduler/worker forward ordinals correspond. Unsupported
pipelining/preemption/concurrent traffic is outside the dedicated runner scope.

The display top-8 is descending score, then expert ID. Scheduler selection is
recorded separately, retaining its existing score/residency/ID tie-break. Score
coverage is descriptive; it does not establish useful transfer completion.

## Residency and timing semantics

All snapshot reads execute on the existing owner thread inside transitions. No
extra lifecycle poll is added. Async snapshots use actual EMPTY, LOADING, READY,
and RETIRING states, generation, submitted/settled flags, reader dependencies,
and a possible retained predecessor. A predecessor may briefly be EMPTY before
its metadata link is detached; that is legal. Cache/protection snapshots include
locked/protected keys and recency where available. A synchronous reservation is
separate trace metadata; the sync cache does not expose a LOADING state machine.
The report does not turn that diagnostic phase into a physical residency claim.

Scheduler hits distinguish LOADING and READY. Acquire may make a LOADING expert
safe for compute by inserting its existing GPU dependency, while the manager
still has not observed READY. Completion observation is distinct from physical
completion. Origin context follows a load across later passes. Trace request
identity does not use the backend's legacy placeholder `worker` attribution.

Clock domains explicitly include Linux boot ID and time namespace. The merger
only subtracts host monotonic clocks when all producers have the same verified
domain. Otherwise it preserves producer/causal order, leaves relative times
unavailable, and reports uncertainty. UTC wall clocks are readability aids,
not a cross-process synchronization mechanism. Equal timestamps have deterministic
producer/sequence tie-breaking. IDs use locked per-producer counters; no unsafe
cross-process global counter exists.

Timing-enabled CUDA events bracket target/draft/router/expert submissions, H2D
copies, and compute acquire waits. Event-specific resolution occurs in explicit
post-response worker RPC processing. No additional global synchronization is
introduced in the hot path. Existing sync-mode global fences and async mandatory
predecessor waits remain unchanged and are observed.

Unavailable or approximate information:

- Exact internal fused-kernel starts/ends and absolute host-aligned GPU timestamps.
- Per-token device completion times for proposals (values use existing readback).
- Physical transfer completion instant (normal poll observes it later).
- HTTP/network arrival in this offline runner.
- Whether unused resident prefetches become useful after the capture.
- Total instrumentation overhead without a separately authorized paired run.

CUDA elapsed times are stream brackets and can include scheduling gaps. Host
`wait_event` submission is not a host stall. Largest host wait/readback brackets
are listed with explicit qualifications. Observed late demand, unused evicted
prefetches, score overlap, and cross-pass identity reuse are kept separate from
causal hypotheses. A cache trace observes manager state, not all GPU allocation
activity.

## CPU validation and sample

```bash
VPR_TRACE_EXECUTION=0 .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m residency.trace_synthetic \
  --output-dir experiments/execution_trace_synthetic_new
.venv/bin/python -m residency.trace_report \
  --trace experiments/execution_trace_synthetic_new/execution_trace.jsonl
```

The deterministic synthetic routing fixture exercises two 48-layer verification
passes, complete correct/incorrect top-8 predictions, 64 slots, async lifecycle
manual events, late prefetch, evictions, a rejected/discarded suffix, accepted
prefix, bonus token, and retained cross-pass expert reuse. Host durations measure
fixture execution only; it contains no simulated CUDA timing presented as real.
Sample artifacts are ignored under `experiments/execution_trace_synthetic_v4/`.

The validator distinguishes violations, gaps, and timing/lifecycle uncertainties.
It checks producer order, required clocks/schema, proposal linkage, rankings,
accepted/emitted prefixes, final emitted output, submission/completion, slot
ownership, generations, reader/predecessor state, and READY safety. It cannot prove
physical CUDA safety from observations alone. Existing pre-capture ownership is
an explicit baseline. Incomplete captures do not support full lifecycle claims.

## Changed-source map

Project: `residency/execution_trace.py`, `execution_trace_runner.py`,
`trace_report.py`, `trace_synthetic.py`; guarded hooks in `cache.py`,
`cuda_transfer.py`, `execution.py`, `observation.py`, `scheduler.py`,
`transfer_lifecycle.py`; `tests/test_execution_trace.py`; this document and
patch provenance in `patches/cpu_expert_loading/manifest.json`.

Fork: `vllm/renderers/base.py`; `vllm/v1/engine/{llm_engine,core}.py`;
`vllm/v1/core/sched/scheduler.py`; `vllm/v1/worker/gpu/{model_runner,
proposal_identity,async_utils}.py`; `vllm/v1/worker/gpu/spec_decode/
target_dependent_ar/speculator.py`; `vllm/model_executor/models/qwen3_moe.py`;
`vllm/model_executor/layers/fused_moe/runner/moe_runner.py`.

Only instrumentation/reporting is added. No weights, predictor coefficients,
router/sampler logic, scheduling candidates, eviction policy, transfer ordering,
or supported speculative configuration is changed. No packages are installed,
installed vLLM sources edited, or GPU workloads run during implementation.

## Correlation correction after Stage 2 review

Generation records now use `origin_pass_id` for the target forward supplying the
proposal state. `proposal_id` identifies the published proposal. Only an actual
`prediction.consume` event assigns `consumer_pass_id`; generation records retain
null consumers permanently. The report's relationship summary resolves later
consumption separately without modifying event timestamps or pretending that
consumption was known when scores were generated. Unused predictions stay
explicitly unconsumed. Draft identity may be resolved from recorded operation
ancestry after publication; that does not assign a future consumer.

The synthetic fixture previously inherited a stale proposal ID for its second
Ridge call. The collector also used `verification_pass_id` for generation events,
which conflated the origin forward with a future consumer. Both event production
and the report now distinguish those concepts. The worker establishes the trace
pass before proposal matching, including observation-only consumption, without
moving any inference or matching operation.

An empty accepted prefix is explicitly rendered as `Accepted speculative tokens:
0`, with rejected position/token, discarded suffix, replacement/bonus and a
separate emitted-token event. It is never represented by the missing-data dash.

Updated sample: `experiments/execution_trace_correlation_v2/execution_report.md`.
It includes excluded prefill proposals, ordinary decode bootstrap, two full
48-layer verification passes and a final unused prediction. Bootstrap contexts
have no synthetic MoE measurements; their tables explicitly show unavailable.
Validation checks origin mismatches, premature/duplicate consumption, prefill
consumption/publication, and missing consumer target identity. No GPU validation
has been performed.

## Recovery of the first GPU trace

The 20261106T024604.562603Z run saved one 313,425-event worker shard.
Every line parses, event IDs are unique, and sequences run from 1 through
313425 without gaps. The producer ID starts with frontend PID 8242, but all
recorded event PIDs are worker PID 8281. vLLM forks after the frontend imports
execution_trace, inheriting the collector UUID, output path, and in-memory state.
Worker flush publishes first; frontend flush collides. The frontend exception
handler retries because its process-local flushed_path is still None. Existence
alone was not used to infer successful writing: the entire shard was parsed and
its sequence checked. This is a structurally intact worker shard, not a complete
request capture. Frontend metadata/submission/completion and final worker metadata
are absent. No raw producer file was modified.

The fix resets collector/context state after fork. Finalization freezes the
snapshot under the lock, writes and fsyncs a unique staging file, then publishes
with an exclusive hard link. Repeated successful flushes return the same path;
failed staging files remain for inspection and explicit retry writes a fresh
snapshot. Canonical collisions raise. Cleanup attempts once, adds a note on
failure, and never masks the original exception or retries finalization.
Tracing remains opt-in; inference/scheduling and the vLLM pin are unchanged.

Recovery outputs live under the original directory's offline_recovery/:
execution_trace.jsonl, execution_report.md, recovery_summary.json.
Recorded scheduler emissions decode to ` Paris. The capital` (four tokens).
Core receipt to last scheduler emission spans 16149.322037 ms, including tracing
perturbation; frontend duration is unavailable. There are four target passes
(one prefill, three verification), three prediction publications and two
consumptions. The third publication has no observed consumer.

Validation reports six gaps, one uncertainty and one violation. The violation
is an accepted-prefix mismatch at event 308614: scheduler proposal values are
[-1, -1] placeholders, while sampled output contains actual IDs. This is an
unresolved instrumentation defect, not evidence of incorrect model inference.
There are 192 routing rows events and 3818 transfer enqueues. Cache transitions
include 3818 reservations, submissions, completions, READY transitions and
evictions, plus 3699 acquisitions/releases/reader completions. No cache ordering
violation is reported. Missing final boundaries prevent a completeness claim.
CUDA brackets are stream durations, not host-aligned kernel timing.

CPU validation: unittest discover -s tests -p 'test*trace*.py' ran 31 tests,
including actual fork isolation, repeated flush, collisions, staging failure
and retry, cleanup failure, ordering/duplicate rejection, and incomplete offline
report recovery. No GPU request was launched during repair or recovery.
