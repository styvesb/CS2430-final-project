# EAGLE-3 to residency integration proposal

Design only; implementation requires approval. Baseline preserved at project
`d794c86` and vLLM `b57c2b4`. The current CPU-backed path rejects speculative
configuration, uses `predicted_per_layer=0`, and starts `begin_pass(None)` inside
`CachedExecution.apply` at layer 0. Connecting a controller without changing
that ownership would start a pass twice. These are explicit integration blockers.

## 1. Establish proposal/verification identity with predictions disabled

First implementation step: add a worker-owned proposal identity handoff in the
isolated V2 runner and CPU tests using fake batches, without enabling speculation
or changing cache decisions. Identity should contain worker/request generation,
request ID, monotonically increasing proposal sequence, and target start position.
Retain proposed token IDs/positions as association checks. Do not derive identities
from trace filenames, batch row numbers, or accepted-token counts alone.

Inspect the actual EAGLE proposer selection and prove the capture locations below
are used before enabling GPU validation. In `v1/worker/gpu/model_runner.py`, the
call to `self.speculator.propose(...)` occurs after target sampling in the output
processing path. Publish the identity with the completed proposal and carry it
alongside the request's draft-token state into the *next* `execute_model` input.
The next worker input must match request generation, positions and proposed
suffix before consuming a pending identity. Do not recompute its sequence at
verification time. Changes to worker/scheduler data transport may be necessary;
a worker-only counter without checking actual scheduled tokens is insufficient.

Tests: two proposals in order, cancellation/reused request ID, batch-row reuse,
partial/truncated scheduling, zero drafts, prefill, dummy/profile runs and errors.
Missing/mismatched identity discards prediction state and selects demand-only.
Initially decline predictions for truncated/adaptive proposals rather than
silently changing the trained feature contract. Acceptance remains untouched.

## 2. Restore EAGLE-3 with a demand-only speculative baseline

Narrow the `cpu_backed.validate_config` speculation rejection only after checking
that CPU-backed selection applies to target routed experts, not draft layers.
Keep single request/GPU, BF16, eager and existing parallelism exclusions. Load the
existing EAGLE weights through their normal path. Set two speculative tokens,
matching the trained `(2,2048)` feature contract; disable adaptive proposal length
for this first supported configuration. Explicitly reject other lengths.

Validate proposal/verification identities and target expert execution, then one
short request with approval. This creates the fair baseline for later guided
runs: EAGLE-enabled demand-only execution. Comparing guided EAGLE against the
current non-speculative smoke would confound speculation and residency effects.

## 3. Capture features and validate Ridge in observation mode

Candidate capture points in
`v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py` are
`sample_hidden_states = last_hidden_states[last_token_indices]` immediately before
the first `sample_draft`, and `last_hidden_states[:num_reqs]` before subsequent
`sample_draft`. Preserve draft-step order; do not substitute target/auxiliary
hidden states or accepted-token features. Capture only real two-step proposals,
copying any reusable views before they are overwritten. Publish after
`on_multi_step_decode_end` and before returning the proposal. Cover early returns
and reset paths; the prior installed tracing patch is a reference, not an active
hook in this checkout.

Load `RidgeArtifact` once per worker from
`experiments/residency_ridge_alpha10000_v1/draft_ridge.npz`; verify its recorded
SHA-256 and feature schema. Preserve float16 dataset rounding, float32 C-order
flattening, scaler operations and flat output `layer*128+expert`. Compute one
`(48,128)` matrix without labels or routing. Copy only the two required vectors
from GPU to CPU, preferably together after proposal completion. The synchronous
first version measures this unavoidable synchronization/CPU projection cost;
it must not claim overlap or a speedup.

Reuse `PredictionMailbox` and `DraftResidencyController` for one-shot consumption.
Observation mode computes/associates scores but leaves residency demand-only.
This separates alignment correctness and predictor cost from speculative loads.
Tests should prove the next target verification consumes the right proposal once,
with identical preprocessing to artifact validation. Save minimal pass evidence
in isolated test outputs, not training data or an altered dataset split.

## 4. Enable bounded guided admission

Move verification pass start/end ownership to the runner/controller. The model
layer boundary should advance an already-started pass; prefill/profile/missing
predictions explicitly start demand-only passes. Remove the layer-0 unconditional
start in guided mode to avoid double starts. The last layer finishes scheduling;
request cancellation and target exceptions reset controller and scheduler together.

At matching verification start, consume scores and call `begin_pass(scores)` before
the first target MoE demand. Use the existing four-layer window and per-layer top-K
rankings (initial proposed K=8, a documented configuration, not a tuned result).
Keep layer deadlines primary. Absolute Ridge magnitudes must never compare value
across layers; within-layer ranking and residency ties are supported by the
existing scheduler. Actual top-k routing remains unmodified input to
`ensure_experts`, including rejected verification positions.

Preserve the same global slot budget, pinned owners, locked in-flight groups,
mandatory demand override, expired protection release and token grouping.
Speculative loads may skip rather than evict protected/more valuable experts;
mandatory demand may break prediction protection. Eight slots can be filled by
one layer's candidates, leaving no opportunity to retain all four layers; do not
silently enlarge the budget or imply a four-layer window guarantees preloading.

`begin_pass` and `finish_layer` currently transfer synchronously. This is early
admission, not transfer/compute overlap. Avoid repeated projection, copies or
barriers at every layer and avoid disk traces in the live path. Verification
must not wait for a nonexistent or mismatched prediction. Keep experimental
admission optional with a documented cap/disable switch if synchronous speculative
loads consume too much critical-path time. Genuine nonblocking, late-result
fallback requires a later CPU prediction task with readiness checks, stale-result
cancellation and explicit deadlines; do not quietly change the initial timing
policy or add asynchronous expert transfers in this stage.

## 5. Verify correctness, then measure fairly with separate approval

First: CPU lifecycle tests, real-block guided-versus-demand output comparison,
and a short EAGLE target verification correctness test with deliberately wrong,
missing and stale predictions. Check proposed/accepted token alignment, completed
passes, identical router decisions, expert ownership, fixed slot pointers and
budget. Full-model numerical equivalence remains an independent test requirement.

Minimal later measurements per request/pass: feature GPU-to-CPU readiness/copy
cost, feature preprocessing and Ridge projection wall time, planning/admission
time, mandatory transfer wait, speculative versus demand loads/bytes, evictions,
demand hits/misses, and total transfers (including extra speculative traffic).
Use `perf_counter_ns` for CPU stages, CUDA events where appropriate for GPU work,
and explicit synchronization only in measurement modes that require it. Report
whether a measurement includes waiting; do not equate enqueue time to transfer
completion. Avoid double-counting demand that was served by speculative loads.

Measure request wall time, time to first token, decode latency and output token
count across paired runs. Baseline and guided runs must use the same EAGLE model,
two-token proposal configuration, acceptance algorithm, prompt IDs, seeds,
precision, cache bytes, kernel, BLAS thread budget, instrumentation and warmup.
Reset cache at identical request boundaries; distinguish cold and warm runs.
Record speculative-token/accepted-token counts to detect changed work. Include
observation mode to isolate predictor overhead. Select knobs on validation only;
retain prompt-family isolation and do not touch the held-out test split during
development. Repeat/randomize run order only in an approved evaluation stage.
Make no latency/throughput claim from cache counters or this one smoke test.

## Approval boundary

No implementation in this proposal has been performed. Recommended next action
is milestone 1 alone: CPU-tested proposal identity transport and reset semantics,
with no Ridge invocation or changed scheduling. Review that contract before
relaxing the speculative-runtime guard or launching GPU work.

Milestone 1 status: CPU-tested identity transport/lifecycle is implemented behind
`VLLM_RESIDENCY_PROPOSAL_IDENTITY=1` (default off); see RESIDENCY.md. Later milestones
remain proposals. No predictor or speculative runtime enablement was added.

Milestone 2 status: completed with CPU tests and an approved real EAGLE-3 GPU
smoke. The supported baseline uses synchronous scheduling, two draft tokens,
standard acceptance and the unchanged 72 MiB demand-only target cache. All five
supported echoed identities matched real verification inputs. See RESIDENCY.md
for exact evidence and prefill fallback limits. Milestone 3 remains a proposal:
no draft-feature capture for Ridge or Ridge inference has been integrated.

Milestone 3 status: completed in explicit observation-only mode, with CPU tests
and an approved EAGLE GPU smoke. Six supported captures produced six predictions;
five were consumed at matching verifications, and one final unused score was
cleaned up. The original artifact SHA/schema and exact scaler preprocessing are
validated; observer scores never reach residency decisions. See RESIDENCY.md
for timings, evidence and precision-correction details. Milestone 4 remains a
proposal requiring approval; scheduler/pass ownership has not been changed.

Milestone 4 status: completed with runner-owned guided passes, the unchanged
four-layer K=8 scheduler, synchronous mandatory fallback, 98 passing CPU tests
and an approved cold-cache three-mode GPU correctness comparison. Output tokens
matched in all modes and all accounting/budget checks passed. Guided mode reduced
mandatory loads but increased total transfers in this smoke; no benefit is
claimed. See RESIDENCY.md for exact evidence and limitations. Milestone 5 remains
unapproved and has not begun.

Milestone 5 approval covers Phase A and Phase B preparation only. Instrumentation
and CPU-tested per-request measurement preparation are implemented; see
PERFORMANCE_EVALUATION_PLAN.md for the frozen validation pilot/baseline commands
and timing definitions. GPU evaluation and the later parameter study have not
run and require further approval.
