# Milestone 5 — Phase A complete; Phase B pilot wrapper fixed on CPU

No GPU experiment was launched for Phase A. The approved Phase B API pilot failed
in its streaming wrapper during the first unmeasured demand warmup. The CPU fix
below requires a separately approved GPU pilot retry before the full baseline.
All work remains on the
existing project and isolated vLLM feature branches; installed vLLM and `.venv`
are preserved. No downloads, retraining or dataset changes are required.

## Audit and timing definitions

Successful expert loads are classified once: predicted admission increments
speculative count/bytes; a demand miss increments mandatory count/bytes. A demand
hit after speculative admission increments only hits and the new
`demand_hits_on_speculative_load` subset counter. It adds no load or bytes. This
subset counts lookups, not unique useful prefetches. Load-origin tags are removed
on eviction and replaced on reload; tags survive a warm-cache boundary. Neither
these tags nor timers participate in victim selection.

Assertions: total successful loads = speculative + mandatory; demand misses =
successful mandatory loads; each byte count = expert loads × 9,437,184. Cache
hits/misses refer to unique experts within each executed token group, not token ×
top-K selections. Failed partial transfers remain outside successful-load
accounting and invalidate an evaluation request. The saved Milestone 4 reports
passed this audit. Guided pass ownership, one-shot identity consumption, missing /
prefill fallback and exception cleanup passed the existing/new CPU suite.

Host `perf_counter_ns` clocks surround existing calls; no CUDA event or fence was
added to normal execution. Existing synchronization remains necessary for cache
correctness. Timing fields:

- Feature clone enqueue: CPU time to enqueue the two GPU snapshots; GPU clone
  execution is not separately timed.
- Identity readiness: existing draft-token/computed-position CPU reads, including
  pending proposal GPU work and their transfers. Common to all three modes with
  identity tracing. Do not charge all of it to Ridge.
- Feature copy: existing stacked feature conversion/D2H/readiness wall time;
  preprocessing and projection retain Milestone 3 definitions.
- `speculative_admission_ns` and `mandatory_admission_ns`: inclusive blocking cache
  admissions, including victim synchronization, slot copy and completion fences.
- Store `pre_copy_wait_ns`, `blocking_copy_ns`, `post_copy_wait_ns`: nested detail
  around the same two preexisting load fences and blocking copies.
- `planning_control_ns`: begin/prepare/finish wall time minus speculative admission
  and release waits inside those methods. It includes ranking, bookkeeping and
  Python instrumentation overhead, not a pure kernel-independent scheduler cost.
- `planning_release_wait_ns` is the release-wait subset inside planning;
  `release_wait_ns` also includes release calls outside planning, potentially
  waiting for expert compute. The old `planning_admission_ns` remains inclusive.

Do not sum inclusive planning with its admission subcomponents or store timers
again. These are CPU-observed critical-path intervals, not an independent GPU
compute/copy decomposition. Common instrumentation overhead is present in all
modes. No async transfers or policy changes are implemented.

Frontend request timing starts before engine input processing/tokenization and
ends on final delivery. Offline `LLM.enqueue` forces FINAL_ONLY in this revision;
the prepared driver instead uses V1 `llm_engine.add_request` with CUMULATIVE
outputs and `step`. Raw prompt input is supported but deprecated in pinned vLLM
0.32.0; the pilot must verify the API and streaming event counts.

TTFT is first observed nonempty delivery minus start. Decode delivery time is
last token delivery minus first, distinct from completion-tail delay. Speculative
bursts keep their cumulative counts/timestamps; there is no fabricated per-token
latency inside a burst. Decode/(N-1) is explicitly amortized, not measured ITL;
N<=1 gives null. RPC diagnostics and cache-reset fences are outside request clocks.

## Frozen prompts and configuration

Source: existing `prompts/workload_v2.jsonl`, validation only, no held-out test
inference. Explicit fixed IDs:

| ID | Category | Local tokenizer input tokens |
|---|---|---:|
| alpaca_002962 | general | 9 |
| mbpp_000025 | coding | 25 |
| gsm8k_000563 | math | 64 |

These are a small explicit pilot subset, not a representative workload claim.
Existing unresolved semantic family audits for public data remain; splits are
not altered. The prepared manifest includes original text/IDs/families/splits,
frozen workload SHA, seeds and configuration; modified prompt/split/budget fields
are rejected. Run provenance records manifest/script hashes, both Git revisions,
Python/thread settings and local checkpoint config/index hashes. Large weights
are not recopied or hashed as part of timed requests.

All cases: same local target/EAGLE weights, fixed two-token proposals, standard
acceptance, adaptive disabled, seed 2430 and greedy sampling, BF16, eager,
compilation/graphs/EP/quantization off, one request/GPU, synchronous scheduling,
prefix caching disabled, 72 MiB global cache, K=8/window=4, CPU thread limits 4.
Model length 256 and batched-token budget 128 accommodate all selected prompts;
measured/primer output limit 24, warmup output limit 12, normal EOS behavior.
These common context limits differ from earlier 64-token smoke limits and are
explicitly frozen for this new evaluation. Actual token counts are recorded.

Each mode/repeat warms every selected prompt before measurement. Cold means an
empty logical expert cache in the same physical pool. Warm means prime the same
prompt in the same mode, retain its final eight resident experts, then reset
counters/metadata while preserving residency/recency/origins. Warm does not mean
KV prefix reuse or a fully resident model. Mode switches require inactive passes;
all reset fences precede timing. Source/weights/Ridge loading is outside requests.
The artifact stays loaded once first used; later demand blocks perform no Ridge
inference, even if the observer object remains allocated from a prior mode.

## CPU preparation completed

```bash
.venv/bin/python -m residency.performance_eval --prepare --pilot \
  --output-dir experiments/performance_pilot_plan_v2
.venv/bin/python -m residency.performance_eval --prepare \
  --output-dir experiments/performance_plan_v3
```

Those paths already exist; preparation refuses overwrites. Use new paths when
regenerating. Preparation reads only local prompt metadata; it loads no model.

## GPU pilot — first attempt failed; retry requires approval

The approved first attempt used the command below and validated the frozen
manifest: `alpaca_002962` is a validation prompt, with 12 planned requests (6
measured). Each mode has one warmup, measured cold request, primer and measured
warm request. It failed with `RuntimeError: No final output` before any measured
records were saved. Preserve `experiments/performance_pilot_v1.log` and the
`manifest.json`, `run_info.json` and `failure_report.json` in
`experiments/performance_pilot_v1/`. Latency, output equivalence, acceptance and
transfer accounting were not established. Both processes exited; no retry or
larger baseline was launched.

Root cause: isolated vLLM's `InputProcessor.assign_request_id()` preserves the
supplied UUID as `external_req_id` and adds a random suffix to the internal ID.
`LLMEngine.add_request()` returns that internal ID, whereas the output processor
sets `RequestOutput.request_id` to the external ID. The wrapper incorrectly
filtered outputs using the returned internal ID, discarding matching streamed
responses. The original fake engine used identical IDs and missed this contract.

The wrapper now retains the supplied external UUID for filtering. Its current
flow needs no returned internal ID for bookkeeping. CPU regression tests use
different internal/external IDs, ignore unrelated and internal-ID outputs,
retain the correct final response, reject partial/empty/unmatched streams, and
check exact fake-clock TTFT, decode delivery, completion tail and token counts.
The focused suite passed 9 tests; the complete CPU suite passed 107 tests (log:
`experiments/phaseB_stream_id_fix_cpu_tests.log`). No model, cache, scheduler,
Ridge or vLLM source changes accompany this fix. Live validation remains pending.

This is the original attempted command; its output directory already exists.
A separately approved retry must use new output/log paths to preserve evidence.

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 \
  .venv-residency/bin/python -m residency.performance_eval --run-gpu \
  --manifest experiments/performance_pilot_plan_v2/manifest.json \
  --output-dir experiments/performance_pilot_v1 \
  > experiments/performance_pilot_v1.log 2>&1
```

One general validation prompt, one repeat, three modes × cold/warm = 6 measured
requests; 3 warm primers and 3 mode/prompt warmups = 12 total requests. One model
load. Estimated 12–20 minutes on the existing L40S, 80–95 GiB host plus ~100 MiB
Ridge, 25–30 GiB GPU peak (KV/workspaces included), fixed 72 MiB expert pool.
Compute cost = approximately 0.20–0.33 × your instance hourly rate; rate is unknown.

Establishes live streaming timing/API compatibility, balanced accounting,
proposal/acceptance diagnostics, cache-state control and per-request records.
Require >1 delivery event when multiple decode steps occur, valid timing order,
unchanged output/work across modes/cache states, and no new errors. Inspect logs
for compilation/warmup inside measured intervals before approving the full plan.
This tiny fixed-order pilot is not sufficient for a performance conclusion.

## Fixed baseline — separate approval after pilot, not run

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 \
  .venv-residency/bin/python -m residency.performance_eval --run-gpu \
  --manifest experiments/performance_plan_v3/manifest.json \
  --output-dir experiments/performance_baseline_v1 \
  > experiments/performance_baseline_v1.log 2>&1
```

Three validation prompts × three modes × two cache states × two repeats = **36
measured requests**, plus 18 warm primers and 18 mode/prompt warmups = 72 total.
Mode block order reverses on repeat 2 to reduce order bias; this is not full
randomization, and two repeats do not support strong tail/statistical claims.
Expected 30–60 minutes including one model load, with the same memory bounds.
Cost = approximately 0.5–1.0 × your instance hourly rate; no rate was assumed.
These are estimates, not measurements; the pilot should refine them.

Each requests.jsonl row includes prompt/request ID, mode/cache state/repeat/seed,
client latency/TTFT/decode/burst delivery events, output token IDs/count/text,
accepted/verified/proposed draft counts and acceptance rate (accepted / verified,
null when no verified drafts), Ridge timings/rejections, transfer timing/counts/
bytes, planning counters and cache hits/misses/evictions. Startup, primers and
warmups are excluded from measured per-request worker counters. Summary flags
output differences across modes and cache states and differences in speculative
work. Any mismatch fails after preserving raw records; investigate before comparing
latencies. Report paired per-request differences first, cold/warm separately;
aggregate only after checking work equivalence and errors. Do not use a higher
cache hit rate as evidence of an end-to-end benefit.

## Phase C boundary

Milestone 4's 911 fewer mandatory loads versus 1,920 extra speculative loads
explains the net 1,009-load increase in that smoke. Phase B must establish whether
request latency is helped or harmed and which blocking stages dominate. Only then
propose a small validation-only top-K study; consider window changes only if the
measured admission/protection behavior justifies them. No sweep, K/window changes,
held-out evaluation or predictor training is implemented in Phase A. GPU execution
and any Phase C study require approval.

## Phase C1 — bounded instrumentation (CPU validation only)

The cache now exposes `execution.load_lifecycle`. Load IDs increase for the
lifetime of the cache, including across request counter resets. An attempted
transfer reserves an ID; failed transfers may leave gaps, but never publish a
successful load. Each resident record has its expert key, origin, load pass,
first demand pass/use ordinal, demand-use count and residency status. Demand use
means a unique expert lookup in a successfully ensured token group, not a token
count or kernel-completion timestamp. Failed requests cannot establish useful
execution and must be excluded from comparisons.

`speculative_unique_used` counts each newly loaded speculative instance once;
`speculative_never_used_so_far` includes unused evicted instances and unused
residents. The latter may still become useful later. Evicted speculative used /
never-used counters and resident used / never-used counts partition the request's
new speculative-load cohort. Repeated hits remain available through the existing
lookup counter. Warm-cache reset preserves load IDs and lifetime use state but
marks resident instances as carried; their first-use events are reported
separately and do not enter the new-load usefulness denominator.

Eviction events retain victim ID/origin/use state and the initiating admission's
reserved load ID, expert and origin. A mandatory load links to the latest eviction
of that expert in the same pass; `observed_mandatory_reloads` and
`reloads_after_{speculative,mandatory,unclassified}_admission` count these observed
sequences. They do not establish counterfactual avoidability. Completed/aborted
pass events snapshot surviving residents; request diagnostics snapshot current
residency after the request. Abort snapshots are explicitly marked.

Memory is bounded: live records are limited by cache capacity, the current-pass
last-eviction map by the fixed expert universe, and recent event history by 128
entries. Each completion event contains at most one cache's worth of residents.
`events_dropped` reports history truncation. Aggregate counters remain exact;
full per-load histories are intentionally unavailable once samples roll off.
Cold comparison resets clear tracker state; warm resets retain carried metadata.

Transfer timers now partition each existing `pre_copy_wait_ns`,
`blocking_copy_ns` and `post_copy_wait_ns` into speculative, mandatory and
unclassified components. The pooled values are aliases for the sum, not extra
intervals to add. `{origin}_eviction_wait_ns` measures the separate, pre-existing
slot-eviction fence. No fence was added or removed, and copies remain blocking.
Scheduler `demand_ready_wait_ns` measures its existing post-ensure fence;
`release_wait_ns` retains existing group/pass release fences. Admission times
include transfers, eviction fences and diagnostic bookkeeping: do not add their
nested transfer breakdowns to them. All values are host wall times, not isolated
GPU DMA duration or CPU time.

Scheduler detail adds `prediction_ranking_ns`, `protection_rebuild_ns`,
`candidate_sort_ns`, `victim_selection_ns`, `advance_calls`,
`candidates_examined`, `victim_selection_calls`, `victim_candidates_examined`,
`skipped_resident`, `skipped_no_victim` and `skipped_lower_value`.
Examined advance candidates partition into the three skip categories plus
successful speculative admissions on successful runs. Victim-selection timing
includes both demand and speculative calls; these component timers are nested
inside existing planning/demand timing, not additive top-level request phases.
Uninstrumented planning work and timer overhead remain in scheduler control.

CPU validation command (no GPU/model loading):

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python -m unittest discover -s tests -v
```

This instrumentation adds Python bookkeeping overhead that has not been measured
on GPU. Historical Phase B artifacts are unchanged and cannot retroactively
provide unique usefulness or categorized fence measurements. A new experiment
requires approval; no GPU benchmark was run for Phase C1.

Final Phase C1 CPU validation: **117 tests passed**, including 10 focused tests
in `tests/test_load_tracking.py`. Persistent log:
`experiments/phaseC1_cpu_tests_final.log`. Whitespace checks passed. The existing
CPU execution fixture retained identical outputs, 60 loads and 58 evictions
under its 288-byte synthetic budget.

## Phase C2A — prefetch budget interface (no GPU experiments)

`VLLM_RESIDENCY_PREFETCH_BUDGET=0|2|4|6|8` configures the project runtime's
per-layer speculative selection at worker construction; default is 8. See
`RESIDENCY.md` for semantics. This is independent of mandatory router top-8 and
the 72 MiB cache. The frozen Phase B/C1 protocol remains K=8 and explicitly rejects
non-eight overrides, preventing silent configuration/provenance mismatches.
An approved follow-up study must explicitly record its selected budget and keep
all other controls fixed. No budget sweep or new manifest is added here.

## Phase C2B — explicit versioned budget pilot sweep

Protocols `budget-smoke-v1` and `budget-sweep-v1` preserve the frozen validation
prompt, model limits, seed, thread limits, cache size, routing and EAGLE settings.
They explicitly permit K=0/2/4/6/8 and guided mode only; pilot/baseline validation
remains fixed at K=8. K=0 still computes Ridge and uses guided pass ownership.
This controls those costs across K; it is not the earlier demand-only mode.

CPU plan preparation creates separate `smoke.v1.json`, `k{K}.v1.json` files and
a SHA-256 index, exclusively in a new directory. Every plan is validated before
GPU loading. The smoke has a 12-token warmup and 12-token cold measured request
at K=2. It must report active K=2, real predictions/admissions, all 48 target
layers, bounded memory and balanced counters before any sweep request is run.

The sweep uses ascending K order and one model load shared with the smoke. Budget
changes occur only outside a pass: the named worker RPC sets the worker budget
and its environment, while the parent environment matches each manifest. GPU
slot pointers must remain fixed. Each K starts with a cold mode reset and the
same 12-token warmup, followed by the original 24-token measured cold / primer /
measured warm sequence. This is 20 sweep requests (10 measured), plus 2 smoke
requests. Ridge stays loaded after smoke. Output tokens and acceptance work are
checked across K and cache conditions; the smoke output must match their prefix.
Any exception stops the process without automatic retry.

```bash
.venv/bin/python -m residency.budget_sweep --prepare \
  --output-dir experiments/prefetch_budget_plans_v1
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 \
  .venv-residency/bin/python -m residency.budget_sweep --run-gpu \
  --plan-dir experiments/prefetch_budget_plans_v1 \
  --output-dir experiments/prefetch_budget_sweep_v1 \
  > experiments/prefetch_budget_sweep_v1.log 2>&1
```

User approved this smoke and sweep. Estimate about 15 minutes, 80–95 GiB host
RAM and 25–30 GiB GPU memory; no new downloads. Existing paths are never
overwritten. All outputs are experimental artifacts. Ascending fixed order,
one prompt and one sample per condition cannot support significance claims;
cache-state pairs and K=0/K=8 comparisons must be presented separately. Percentage
changes with a zero reference are undefined and must be reported as such.

## Phase C3 — approved capacity smoke and sweep

One validation prompt, seed 2430, BF16/eager, fixed two-token EAGLE-3, K=8,
lookahead=4, existing 12-token warmup and 24-token measured/primer limits. Slot
capacities 8/16/32/64 give real expert payloads 72/144/288/576 MiB. Separate
versioned manifests and a hash index are generated from checkpoint metadata.

Each capacity uses a fresh worker. First run a 16-slot smoke with a warmup and
12-token measured cold request in both demand and guided modes. Require output
and acceptance equivalence, pointer stability and capacity/accounting checks.
Only then reuse that worker for the complete 16-slot block, followed by fresh
8/32/64-slot workers. Every full block contains demand and guided modes, each
with warmup, measured cold, primer, measured warm: eight requests per capacity,
32 total, plus four smoke requests. There are 16 measured sweep records. Fixed
capacity order is 16/8/32/64; mode order is demand/guided. This ordering and one
prompt/sample per condition limit inference about noise or significance.

Before each worker, save NVIDIA memory availability and require one GPU with at
least 30 GiB free. The runtime independently checks cache allocation against
actual free memory before creating its slots. With the unchanged 0.5 GPU memory
utilization, vLLM sizes KV storage after accounting for model/cache allocation.
Expected runtime 35–45 minutes for four checkpoint loads and the short requests;
rough compute cost is 0.6–0.75 times the instance hourly rate (rate unknown).
Sequential workers use about 80–95 GiB host memory and 25–30 GiB GPU memory.
No concurrent model instances, automatic retries or larger workload are allowed.

```bash
.venv/bin/python -m residency.capacity_sweep --prepare \
  --output-dir experiments/capacity_plans_v1
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 \
  .venv-residency/bin/python -m residency.capacity_sweep --run-gpu \
  --plan-dir experiments/capacity_plans_v1 \
  --output-dir experiments/capacity_sweep_v1 \
  > experiments/capacity_sweep_v1.log 2>&1
```

All output paths are exclusive. Parent and per-capacity logs are preserved. Any
failure stops before starting the next capacity. No readmission guard is added.
