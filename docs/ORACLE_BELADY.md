# O4 — CPU implementation of Oracle-K8 with Belady-style eviction

Baseline: project `b7eb6a9`, vLLM `144d22b`. No GPU/model startup or performance
benchmark was run for O4. The transfer backend and vLLM source are unchanged.

## Configuration and scope

Set `VLLM_RESIDENCY_EVICTION_POLICY=belady` before worker construction. The default
is `default`, which preserves the original victim selection. Invalid values fail.
Use the existing Oracle-K8 replay flags/trace, 64 slots and K=8; live binding rejects
other capacities/layer counts or K values. Four-layer lookahead remains unchanged.
No new prefetch opportunities or admission callbacks were introduced.

Belady activates only inside a validated, active oracle replay pass. Prefill,
unsupported verification, recording, demand-only and Ridge execution use the
original victim policy. An active oracle pass without its preloaded future index
raises instead of silently pretending to use Belady. Ordinary runtime policy is configured at construction. The later correctness/
benchmark harness can switch policies at an explicitly drained, inactive request
boundary; active-pass switching is rejected. See the live report below.

## Next-use model

`FutureAccessIndex` builds a sparse index from the existing validated routing
records when `OracleTrace` is preloaded, outside timed execution. A demand epoch
is one `(pass, layer)` union of the three verification positions. The live
64-slot cache fits the entire union (at most 24 experts), so execution grouping
and its atomic locking do not change. This granularity is not supported for a
smaller live cache that would split a layer into multiple execution groups.

Next use is inclusive of the current unconsumed layer and queried by binary
search. Progress is derived from `trace.cursor * layers + scheduler.current`:
advancing a completed layer excludes its accesses; starting a new validated pass
advances the trace cursor. The index itself has no mutable progress state.
Reset/abort and request identity checks continue to use the existing oracle
contract. Reset is allowed only at its inactive, externally drained boundary.

The index supports one request's finite supported trace. Multi-request records,
nonconsecutive source proposal sequences and impossible position gaps are
rejected. The validated O3 trace has 15 contiguous supported passes, 720 layer
epochs, 2,654 expert keys and 11,736 indexed uses. Prefill and the initial
unsupported verification are outside this horizon and use the default policy.
“No future use” means no remaining use in this recorded horizon, not knowledge
of subsequent unknown requests. Arbitrary/incomplete traces are not authenticated
by these structural checks; use the validated source and existing semantic/
actual-routing checks. Observable gaps are rejected rather than fabricated.

## Victim and safety contract

Only `_victim` changes when opted in. It receives the same legal logical
candidates as before: resident mappings minus execution locks, and also minus
prediction-protected keys for speculative admissions. Among these candidates it
selects farthest next use, or no future use first. Equal next uses retain LRU,
then expert-ID tie breaking. Mandatory demand can override prediction protection
as before, but never execution locks. The existing speculative value/admission
guard remains in place after victim selection.

LOADING experts still occupy capacity and remain deduplicated. Victim selection
never manipulates slots, transfer events, readers or generations. A logically
released reader can still be executing on GPU: the existing backend retains its
completion dependency before physical overwrite. Busy selected slots keep the
existing behavior (speculation can skip; mandatory loading waits on the selected
slot's established prerequisites). There is no new busy-slot avoidance policy,
stream, fence or dependency cycle. Mandatory progress retains the original
working-set/locking guarantee and bounded two-generation reuse contract.

This is constrained Belady-style eviction, not a claim of globally optimal
transfer count or latency with protected prefetches and asynchronous execution.

## Cost and diagnostics

Added scheduler counters:

- `belady_lookup_ns`: CPU selection/index-query bracket, nested within existing
  `victim_selection_ns`; do not add the two timings together.
- `belady_lookup_calls` and `belady_candidates_examined`.
- `belady_fallback_calls`: victim queries outside supported active oracle replay,
  not a count of fallback passes.

Execution diagnostics also report the configured `eviction_policy`. Existing
comparison resets clear these counters. Index construction/storage is linear in
recorded distinct layer-expert uses, bounded by existing trace limits. A victim
lookup costs O(C log R), with C <= 64 candidate keys and R occurrences per expert.
No trace scan, disk I/O, CUDA query or synchronization is added per lookup.
Additional inference CPU cost is not yet measured and could offset eviction
benefits; GPU latency improvement is not established.

## CPU checks and remaining gate

All **221 CPU tests passed**, including ten new focused tests covering synthetic sequential MIN versus exhaustive optimal miss
counts; no-future-use/LRU ties; protected/locked candidates and mandatory override;
LOADING duplicate identity; retiring readers, ordered reuse and stale generations;
trace divergence/reset; unknown gaps/request boundaries; configuration bounds;
and two complete CPU Oracle-K8 passes with exact outputs, bounded capacity,
accounting and unchanged scheduling opportunities versus the default policy.
Real GPU correctness and
latency comparison remain separate approval-gated work; no O4 GPU run is implied
by the earlier O3 results.

## Subsequent real-model validation

One-startup correctness and conditional five-repetition comparison passed, with
223 CPU tests. See [ORACLE_BELADY_REPORT.md](ORACLE_BELADY_REPORT.md) for audited
victim legality, fallback behavior, latency/load results and limitations. No async
backend changes were required. The CPU-checkpoint description above is historical.
