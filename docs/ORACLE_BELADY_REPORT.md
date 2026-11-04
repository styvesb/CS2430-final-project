# O4 — real-model Belady correctness and latency comparison

## Result

Completed 2026-11-04 from project `bb9a97f` / vLLM `144d22b`, using **one model
startup**, one untimed correctness request and 30 primer/measurement requests.
All checks passed; **223 CPU tests passed**. No retry or extra model startup.

Belady reduced Oracle-K8 median latency by **37.557 ms (0.339%)** on this prompt,
with a **0.714% reduction in total transfers**. This is a small observed benefit,
not evidence of statistical significance or globally optimal async latency.

| Configuration | Median ms | Mean ms | Sample SD ms | Min ms | Max ms |
|---|---:|---:|---:|---:|---:|
| A: async demand / default | 11656.640 | 11662.507 | 15.635 | 11645.590 | 11679.115 |
| B: async Oracle-K8 / default | 11067.623 | 11081.683 | 20.354 | 11067.036 | 11110.563 |
| C: async Oracle-K8 / Belady | 11030.066 | 11020.473 | 17.893 | 11000.057 | 11038.768 |

Individual milliseconds in repeat order 0–4 (no exclusions):

- A: 11679.055, 11679.115, 11645.590, 11652.137, 11656.640.
- B: 11110.563, 11095.930, 11067.036, 11067.264, 11067.623.
- C: 11038.768, 11031.041, 11030.066, 11002.434, 11000.057.

C/B median speedup ratio: 1.003405×. C/A latency change: -5.375%; B/A: -5.053%.
Within-round C−B differences were -71.795, -64.889, -36.970, -64.830 and
-67.566 ms (median -64.889 ms). This differs from subtracting marginal medians:
latencies drifted downward during the run. Both summaries are reported, with no
statistical-significance claim from five repetitions on one validation prompt.
Median TTFT A/B/C: 1363.799 / 1363.028 / 1366.235 ms; decode delivery:
10292.838 / 9704.695 / 9662.706 ms. These are frontend streaming intervals.

## Frozen protocol and correctness

Same C4F/O3 validation prompt `alpaca_002962`, Qwen3-30B-A3B, EAGLE-3 fixed two
draft tokens, 24 output tokens, temperature 0, seed 2430, BF16/eager/single GPU,
async transfer backend, 64 expert slots (603,979,776 bytes), K=8, lookahead 4,
CPU thread limits 4, GPU utilization 0.5, model length 256, batched-token limit
128, and no prefix caching/adaptive verification. Target routing, oracle ranking,
execution grouping, transfer scheduling and backend were unchanged.

The validated O3 trace was preloaded outside timed requests. Belady correctness
ran first with a CPU-only victim checker: **13,983 legal choices**, comprising
11,406 farthest-next-use choices and 2,577 default-policy fallback choices. It
covered all 15 supported passes and epochs 0–719. The checker was then removed;
its duplicate index queries and CPU cost are absent from benchmark requests.
No trace recording or heavyweight profiling occurred.

All 31 requests matched the saved 24-token output and speculation counts:
17 proposals, 34 proposed tokens, 16 verification events, 32 verified tokens,
7 accepted tokens. Each oracle request matched all 15 supported identities and
all 48 layers, consumed every record, and retained precisely one unsupported
verification fallback plus one prefill fallback. The correctness-only audit
explicitly checked that unsupported forwards selected the original default
victims. Timed Belady requests recorded 2,641 fallback victim queries (64 more
than the cold correctness request because their cache starts full).

Capacity, accounting, CPU-pinned parameter ownership, zero full-expert GPU
parameters outside the pool, stable pointers and drained transfers/readers/
predecessors all passed. Repeated mode changes and request identity resets
passed; shutdown completed. No arbitrary-input full-model numerical equivalence
is claimed.

Five measured warm requests per configuration followed equivalent cold 24-token
same-policy primers and drained retained-cache resets. The correctness request
provided initial kernel warmup. Orders were A/B/C, B/C/A, C/A/B, C/B/A, A/C/B.
All warm-start expert sets were identical across configurations and repetitions.
Startup, primers, resets and diagnostic drains are excluded from timing. Both
oracle modes had exactly **1,649 scheduling advances and 44,640 examined
prediction candidates** per request, with the same K=8 budget and layer boundaries.

## Transfers and overhead

Counts below were identical across all five measured repetitions per mode.
Each transfer moves 9 MiB; exact bytes are saved per request.

| Configuration | Mandatory | Speculative | Total | Cache hits | Evictions | Unique speculative used / unused |
|---|---:|---:|---:|---:|---:|---:|
| A | 14377 | 0 | 14377 | 0 | 14377 | 0 / 0 |
| B | 8617 | 5531 | 14148 | 5760 | 14148 | 5531 / 0 |
| C | 8463 | 5584 | 14047 | 5914 | 14047 | 5584 / 0 |

C versus B: 154 fewer mandatory loads (-1.787%), 53 more speculative loads
(+0.958%), 101 fewer total loads (-0.714%) and 154 more cache hits (+2.674%).
More speculative admissions reflect different residency/victims under the same
admission opportunities; prediction ranking, K and lookahead did not change.
All speculative loads were used; repeated speculative admissions and carried-load
first uses were zero. No unused-load reduction was available over perfect K8.

| Median CPU bracket | B ms | C ms |
|---|---:|---:|
| Oracle lookup/ranking | 39.790 | 39.721 |
| Belady index/selection bracket | 0 | 241.598 |
| Total victim selection | 323.745 | 365.490 |
| Scheduler planning control | 249.279 | 284.743 |

Belady performed 11,406 indexed victim queries over 509,583 candidates per
request: about 44.7 candidates and 21.2 microseconds per query. The 241.598 ms
bracket is nested inside victim selection; it is **not 241.598 ms of additional
cost over the default selector**. Total victim selection increased by 41.745 ms
and scheduler control by 35.464 ms (also overlapping/nested categories).
Oracle lookup/ranking and existing guided GPU feature-clone behavior are common
to B/C. Actual routing checks remain in both end-to-end measurements.

## Interpretation and limitations

Future-aware eviction reduced transfers and observed latency modestly beyond
Oracle-K8. Savings were small relative to the existing request time, and extra
CPU policy work offset part of the potential benefit. This experiment does not
causally separate transfer waiting, queue contention and useful overlap: no new
CUDA tracing or exact DMA timing was collected. Classical MIN miss optimality
does not establish optimality here with atomic group demands, protected
prefetches, existing admission guards, finite trace coverage and asynchronous
reader/slot lifetimes. Hardware clocks were not locked; order was partially
balanced and a temporal drift is visible. Do not generalize this one-prompt
result or treat it as justification for another optimization without approval.

## Artifacts and changes

`experiments/oracle_belady_o4_v1/` preserves manifest/provenance, CPU preflight and
test log, exact executed harness, correctness/victim audit, all 31 generations
and diagnostics, five-repetition statistics, comparisons, compact per-request
metrics, final audit and offline analysis script/log. Full engine log:
`experiments/oracle_belady_o4_v1.log`. Earlier O3/O4 CPU artifacts are unchanged.

The harness now switches default/Belady policy only after draining at an inactive
request boundary, reuses one preloaded index and rejects active-pass switching.
Two new CPU tests cover that boundary and audit removal/legality failures.
No scheduler, predictor, ranking, transfer-backend or vLLM implementation changed
in this validation phase; vLLM remains `144d22b`.

Completed command (do not overwrite/retry existing outputs):

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 \
.venv-residency/bin/python -m residency.oracle_benchmark --belady-comparison \
  --output-dir experiments/oracle_belady_o4_v1 \
  > experiments/oracle_belady_o4_v1.log 2>&1
```

Offline audit: `.venv/bin/python experiments/oracle_belady_o4_v1/analyze_saved.py`.
No MLP, Oracle-K16/K24, transfer optimization or further benchmark was implemented.
