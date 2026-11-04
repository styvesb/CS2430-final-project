# O3 — real-model correctness validated; benchmark pending

2026-11-04. Baseline project `b2db23a`, vLLM `144d22b`. One model startup,
two completed 24-token correctness requests, zero timed benchmark repetitions.
No restart, optimization or runtime/submodule change. Correctness has now been
revalidated offline with the repaired gate; the latency benchmark remains pending.

## Results and stop reason

Actual oracle execution passed the saved-data audit: all 15 supported verification
passes consumed their records exactly once, with semantic input alignment and
exact original expert IDs checked at all 48 layers. Reference and replay output
token IDs matched. Both recorded 17 proposals, 34 proposed tokens, 16 verification
events, 32 verified tokens and 7 accepted tokens. The 64-slot pool remained
603,979,776 bytes with stable pointers, zero full expert GPU parameter bytes
outside it, and no pending transfers/readers/predecessors after diagnostics.
K=8 and four-layer lookahead were asserted at drained mode transitions; the
scheduler/admission code was unchanged.

The benchmark harness then failed at `check_oracle`: it incorrectly required
15 supported oracle passes to equal all 16 verification events. Existing proposal
identity handling intentionally leaves one verification without usable prediction
identity. Oracle replay correctly preserved two demand-only fallback forwards:
one prefill and one missing/mismatched-identity verification. This distinction
also exists in C4F's saved Ridge results (15 guided passes, 16 verifications).
The oracle's `rejected=2` counts these unsupported steps, not routing divergence.

This is a harness assertion defect, not an observed target-routing or tensor
failure. The executed harness was preserved unchanged. The conditional benchmark
never began. No model restart was attempted. Engine teardown completed; GPU free
memory returned to its initial 45,460 MiB. The original run was left uncommitted because its gate did not complete. The
CPU-only harness repair now validates its saved evidence; the benchmark was not
run and no latency conclusion is available.

## Coverage and observed cache use

These are cold correctness requests, not five-repetition warm benchmarks.
Recording included file writes; their raw latencies must not be compared as a
performance result.

| Request | Mandatory loads | Speculative loads | Total loads | Cache hits | Evictions | Unique speculative used / unused |
|---|---:|---:|---:|---:|---:|---:|
| Recorded demand reference | 14377 | 0 | 14377 | 0 | 14313 | 0 / 0 |
| Oracle replay | 8617 | 5531 | 14148 | 5760 | 14084 | 5531 / 0 |

Oracle top-8 selected 5,760 layer-expert uses out of 11,736 distinct actual uses
across the 720 supported layer-passes (49.08%). Those selections covered
11,286 / 17,280 token-expert occurrences (65.3125%). All 5,531 newly loaded
speculative experts were subsequently used; the cache served 5,760 hits. Thus
perfect future information produced useful prefetches in this request, but K8
could not cover the entire three-position union. It is not a globally optimal
latency bound. Oracle lookup/ranking/copy bookkeeping totaled 40.659 ms.

| Mode | Five-repetition median latency |
|---|---|
| Async demand | Not measured |
| Async Ridge | Not measured |
| Async Oracle-K8 | Not measured |

No conclusion about oracle beating demand or Ridge in latency is available.
Ridge was not executed as a benchmark request. Existing guided GPU feature clones
remain unchanged in oracle mode; Ridge CPU feature copying/projection is skipped.
A completed comparison must include and separately report oracle lookup versus
Ridge overhead, as well as per-layer oracle comparison cost.

## Artifacts, tests and continuation

`experiments/oracle_k8_v1/` preserves the manifest with frozen C4F settings/hashes,
exact executed harness, CPU log, reference JSONL routing trace, both generations,
full request diagnostics, `failure.txt`, `baseline_gate_note.json` and the
independent `offline_audit.json`. Full startup/shutdown log is saved as `run.log`
(and the original sibling `experiments/oracle_k8_v1.log` remains intact).

207 CPU tests passed before the original launch. After the CPU-only repair,
15 targeted oracle/harness tests and the full **210-test CPU suite passed**.
Offline audits of both saved requests passed output/work equivalence,
cache/transfer accounting, complete replay and drained-state checks. No new GPU
work or profiling was performed during the repair.

## Exact validation repair

`oracle_expectations()` loads and validates the reference trace outside request
timing. Its supported source identities determine the expected replay count;
recording counters must independently agree with that count. A missing trace
entry cannot silently lower the expectation. Reference verification/forward
counts identify the unsupported verification and prefill counts separately.
`check_oracle()` requires every supported record consumed exactly once, no active
or remaining replay, exactly that many guided passes, and unchanged token IDs
and all proposal/verification/acceptance counters. Unsupported forwards must be
accounted for by the existing demand-only fallback counters and exact reason
counts. Extra fallbacks, rejection events, resets, missing supported matches or
incomplete replay fail the gate. Runtime semantic/routing checks are unchanged:
divergence still raises rather than substituting routing or falling back silently.

The corrected gate accepts 15 supported matches / 16 verification events and
exactly two demand-only forwards (one prefill plus one unsupported verification).
Regression tests reject a missing supported match even when extra fallback
counters are supplied, an incomplete trace/replay, unexpected rejection/fallback,
reset, changed output or acceptance counts. Existing oracle tests continue to
reject actual routing divergence. No ranking, scheduling, cache, routing,
transfer or vLLM source changes were made.

Revalidate saved evidence without GPU/model startup:

```bash
.venv/bin/python -m residency.oracle_benchmark --audit-existing \
  --output-dir experiments/oracle_k8_v1
```

The original `failure.txt`, logs, executed harness and derived artifacts under
`oracle_k8_v1` remain unchanged. The new gate audit and CPU log are preserved
separately in `experiments/oracle_k8_gate_fix_v1/`.

**Correctness is validated for the saved workload**, including its intentionally
unsupported pass; this is not full-model numerical equivalence for arbitrary
inputs. No new GPU startup is needed to resolve the old assertion. A new,
separately approved startup is needed solely to collect the unmeasured latency
benchmark; it should retain per-request correctness checks and use a new
versioned output directory. No benchmark or O4 work is authorized by this report.
