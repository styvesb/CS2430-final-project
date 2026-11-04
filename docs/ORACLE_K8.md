# O2: ground-truth recording and Oracle-K8 replay

CPU-tested implementation on project baseline `0305c5d` / vLLM `8f444cc`.
The isolated runner handoff is committed as vLLM `144d22b`.
205 CPU tests passed (10 focused oracle tests plus the existing 195).
No GPU/model startup or latency evaluation has been performed for O2.

## Opt-in configuration

Default behavior remains Ridge/demand as configured previously. Use one flag:

- `VLLM_RESIDENCY_ORACLE_RECORD=/absolute/new/trace.jsonl`: record a prior
  reference run. The path must not exist; its parent must exist. Prefer a
  demand-only reference (`VLLM_RESIDENCY_GUIDED=0`). Reference latency is not
  an oracle latency measurement: recording writes one complete pass to disk.
- `VLLM_RESIDENCY_ORACLE_REPLAY=/absolute/existing/trace.jsonl`: preload the
  trace once at cache construction. Requires `VLLM_RESIDENCY_GUIDED=1` and
  `VLLM_RESIDENCY_PREFETCH_BUDGET=8`; bypasses Ridge initialization, CPU feature copy and projection. The existing
  guided-mode GPU feature clones remain unchanged and are not consumed.

Both require `VLLM_RESIDENCY_PROPOSAL_IDENTITY=1`, CPU-backed target experts and
supported EAGLE-3 configuration. Flags are mutually exclusive. Preserve the
existing single-request/GPU, eager BF16, fixed two-token, async configuration;
set 64 cache slots for the intended comparison. No cache-capacity default changes.
Do not use a driver that overwrites these flags (the frozen C4F harness does).
O3 needs an explicitly reviewed recording/replay smoke protocol, not a rerun of
C4F with unexamined environment overrides.

## Data and alignment

JSONL schema `oracle-k8-v1`: header specifies 48 layers, three positions, top-8.
Each complete pass records original source identity (worker, request generation,
request ID, proposal sequence, target start and proposed token IDs/positions),
semantic verification input tokens/positions, first-seen request ordinal and
ordered `(48,3,8)` original expert IDs. CPU-visible IDs already materialized by
`execute_routed` are reused; there is no additional GPU copy/synchronization.
Incomplete/aborted recordings are never appended. Recording is bounded to 4096
complete passes; replay rejects files above 64 MiB or 4096 passes. Request and
sequence bookkeeping is bounded by the same limit.

Replay validates schema, routing shapes/ranges/uniqueness and source semantic
consistency before use. It binds first-seen recorded request ordinals to full
live `(worker,generation,request_id)` identities, allowing changed external IDs
and UUIDs across runs. Proposal sequence and target position must increase
within a live request; tokens and positions must match the next trace exactly.
Source proposal sequences/positions cannot repeat. Existing ProposalTracker
remains responsible for transport and live producer/consumer agreement.

At the existing V2 runner consumption boundary, after ProposalTracker verifies
prepared inputs and before `execution.begin_forward`, `begin_verified` selects
only a supported single-request, three-position verification. Prefill, profiling,
missing identity and unsupported/truncated steps receive no scores and retain
demand-only fallback, without consuming a record. A supported replay with a
missing/reused/stale/mismatched record raises `ValueError`; the run is invalid,
not silently reported as oracle execution. Actual routing is compared at every
layer before its existing prepare/admission call. Divergence stops execution;
it never substitutes or forces target routing. Full routing is checked before
publishing/completing a pass. Later-layer divergence may occur after earlier
predicted admissions; discard that run's performance results.

## Ranking and scheduling

For each layer, rank experts by frequency across three positions, then earliest
position of use, then expert ID. Assign unique float32 rank scores 128..1.
The unchanged scheduler selects eight per layer, with existing four-layer
lookahead and the same begin/prepare/finish opportunities, protection, eviction,
mandatory fallback, grouping, execution locks and async backend. Scores encode
within-layer ordering, not probabilities or cross-layer value calibration.
Twenty-four distinct accesses may occur in a layer; Oracle-K8 is perfect future
information under the K8 selection rule, not perfect coverage or optimal caching.

## Ownership, reset and overhead

The runner still owns guided begin/end; recording also works on demand-owned
passes without initializing another scheduler pass. Exceptions/request removal
use existing abort/drain boundaries. Active replay abort invalidates its remaining
records; normal completed request removal does not discard subsequent requests.
`OracleTrace.reset()` explicitly rewinds at an inactive, externally drained
boundary, clearing live identity bindings. It is not automatically coupled to
comparison resets: record/replay the complete ordered workload, or explicitly
reset before repeating it. Never reuse a consumed record implicitly.

Replay performs no disk I/O after construction. Ranking is currently computed
at pass lookup; cumulative `execution.oracle.lookup_ns` includes semantic lookup,
ranking and active-record copying, separate from scheduler planning. Diagnostics
also report completed passes, rejected/unsupported steps, cursor, active state
and remaining records. Counters remain cumulative across explicit rewinds.
No CUDA timing, stream wait or device fence was added. Per-layer comparison and
lookup add CPU cost; include it in end-to-end oracle latency and report it
separately. Do not equate this ideal-information experiment with an implementable
predictor. O3 must freeze prompt/model/artifact/configuration hashes externally;
the trace schema itself does not authenticate model weights or sampling settings.

## CPU verification and next gate

`tests/test_oracle.py` checks frequency/earliest/ID ordering, K8 with 24-access
unions, invalid routing, semantic mismatches, stale/duplicate records, request-ID
reuse, identity rebinding, no replay file I/O, partial recordings, abort/reset,
preload bounds and the actual runner's Ridge-bypass branch. A real CPU
scheduler/cache/execution fixture checks exact outputs, mandatory fallback,
capacity and unchanged begin/prepare/finish/admission counts.

Run `.venv/bin/python -m unittest discover -s tests -v` for the full CPU suite.
O3 remains an approval-gated real-model record/replay correctness smoke: validate
trace completeness, live identity/routing matches, tokens/acceptance, capacity,
loading counts and cleanup before any oracle performance comparison. No GPU
correctness or oracle latency claim is made by O2.
