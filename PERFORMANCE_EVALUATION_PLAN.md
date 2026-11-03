# Milestone 5 — Phase A complete; Phase B awaiting approval

No GPU experiment was launched for Phase A. The new streaming GPU driver and
instrumentation have CPU coverage but are not yet validated on a live engine.
Do the API pilot before approving the full baseline. All work remains on the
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

## GPU pilot — approval required, not run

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
