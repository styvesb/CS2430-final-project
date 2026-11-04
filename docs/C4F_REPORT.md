# C4F — Four-way asynchronous residency benchmark

## Status and reproducibility

Completed on 2026-11-04 with two model startups, 44 successful requests and
20 measurements. No retries, discarded repetitions, policy changes or new GPU
profiling. Baseline project: `d560b8eea479af230667e9b3413563d02484abac`;
vLLM: `8f444ccaf6c5e5181ec6e15f5bb8c58da3f7c253` (unchanged).
195 CPU tests passed, including two new benchmark protocol/statistics tests.
Offline accounting and equivalence analysis passed.

Artifacts are preserved in `experiments/async_comparison_c4f_v1/` (ignored):
manifest and digest, startup provenance, raw generations/all requests/measurements,
logs, completion records, statistics, per-request metrics, correctness audit and
comparison table. `harness_executed.py` preserves the exact measured harness
(SHA-256 `fa31075590aefa736a4b2d229d0230dde5be04c2ed46383979c538a124bf0c9e`).
After measurement, only its baseline guard was relaxed to allow a harness/docs
commit descending from the baseline, while rejecting research-runtime changes.
No measured request logic changed. Model binaries and experiment artifacts are
not committed.

## Frozen protocol

The new manifest embeds the unchanged C3
`experiments/capacity_plans_v1/slots64.v1.json` and hashes the source manifest,
Ridge artifact, target configuration/checkpoint index and draft configuration.
These hashes identify local artifacts; they are not full checkpoint-shard hashes.
Validation prompt `alpaca_002962`: “Describe the process of making a paper airplane.”
No dataset split or predictor changes.

Qwen3-30B-A3B target, existing EAGLE-3 draft, fixed two-token proposals, adaptive
verification off, BF16, greedy temperature 0, seed 2430, eager Triton MoE,
one GPU/request, synchronous runner scheduling, no prefix caching, maximum model
length 256, maximum batched tokens 128 and GPU utilization 0.5. CPU expert storage
and pinning remain unchanged. Cache: 64 slots, 603,979,776 bytes (576 MiB), K=8,
four-layer lookahead. All three CPU thread limits are 4.

Startup 1 loads sync once and runs A (demand) and C (guided). Startup 2 loads async
once and runs B (demand) and D (guided), enabled before model construction.
Each startup has one 12-token warmup per policy, then five rounds with two
24-token measured requests per round. Every measurement follows a cold-reset
24-token primer in the same policy, then a drained warm reset retaining expert
weights but resetting diagnostics. Resets, primers, diagnostics and startup are
outside request timing. Demand/guided order alternates each round; async begins
with the reverse order. No weights are reloaded between repetitions.

Each measured request starts with 64 resident experts. Starting expert sets are
identical across repetitions and between A/B and C/D respectively. They differ
between demand and guided: the primer recipe is equivalent, but policy-generated
cache contents are deliberately retained, not forcibly made identical. New
request IDs and disabled prefix caching prevent KV/prompt-cache reuse.

C4E's optional CUDA event/queue-scan collector and profiler annotations were off.
C1 lifecycle and intrinsic C4B counters remain enabled in all configurations.

## Correctness gate

All 44 requests completed with a final response; all 20 measurements were saved.
All 24-token primers/measurements had identical output token IDs, with text:

> The process of making a paper airplane involves several steps, starting with selecting the right paper. A standard sheet of 8

Every 24-token request recorded 17 proposals / 34 proposed tokens, 16
verifications / 32 verified tokens and 7 accepted tokens (7/32 = 21.875%).
The four 12-token warmups also matched each other in tokens and speculation.
All 48 target layers executed, with 96 pinned CPU expert parameter tensors,
zero full expert GPU parameter bytes outside the pool, stable pool pointers
within each startup and peak occupancy 64. Lifecycle submission/completion,
reader acquisition/completion and eviction deltas matched cache accounting.
All pending transfers, readers and retained predecessors were zero after drains;
both engines shut down successfully. Pointers need not match between processes.
This establishes token/work equivalence for this workload, not full-model
numerical equivalence for arbitrary inputs.

## Latency results

Milliseconds; sample standard deviation; all five measured warm repetitions
retained in repeat order. A=sync demand, B=async demand, C=sync guided,
D=async guided.

| Mode | Median | Mean | SD | Min | Max | Individual values |
|---|---:|---:|---:|---:|---:|---|
| A | 12668.601 | 12669.041 | 3.555 | 12664.783 | 12674.044 | 12666.999, 12674.044, 12668.601, 12670.780, 12664.783 |
| B | 11676.493 | 11676.611 | 2.793 | 11672.709 | 11679.799 | 11679.799, 11675.373, 11672.709, 11676.493, 11678.680 |
| C | 13483.430 | 13482.667 | 6.755 | 13473.513 | 13492.278 | 13480.469, 13483.430, 13492.278, 13483.647, 13473.513 |
| D | 11691.980 | 11691.794 | 3.414 | 11688.012 | 11696.736 | 11688.012, 11696.736, 11692.985, 11691.980, 11689.258 |

| Comparison | Median latency change | Baseline/new speedup ratio |
|---|---:|---:|
| B vs A: async demand | -7.831% | 1.084966× |
| D vs C: async guided | -13.286% | 1.153220× |
| D vs B: adding guidance to async | +0.133% | 0.998675× |
| C vs A: adding guidance to sync | +6.432% | 0.939568× |

Within-startup paired guided overheads (%) were C/A:
6.422, 6.386, 6.502, 6.415, 6.386; D/B:
0.070, 0.183, 0.174, 0.133, 0.091.
B/A and D/C are sequential-startup comparisons, not randomized paired trials;
repeat-index ratios in JSON must be interpreted accordingly.

| Mode | Median TTFT ms | Median decode delivery ms |
|---|---:|---:|
| A | 1503.680 | 11164.894 |
| B | 1365.077 | 10310.435 |
| C | 1504.461 | 11978.768 |
| D | 1365.698 | 10325.970 |

TTFT is request submission to first streamed cumulative output; decode delivery
is first to last output delivery, not individual GPU token latency. Speculative
output can arrive in bursts. Raw per-request timings are saved.

## Cache, transfers and host overhead

Counts below were identical in all five repetitions and across transfer modes
within each policy. Each load moves 9 MiB; exact origin-specific bytes are saved
per request. Guidance transfers 603 more experts (+4.194%) than demand.

| Policy | Mandatory | Speculative | Total | Cache hits | Evictions | Unique speculative used | Unused speculative |
|---|---:|---:|---:|---:|---:|---:|---:|
| Demand (A/B) | 14377 | 0 | 14377 | 0 | 14377 | 0 | 0 |
| Guided (C/D) | 9440 | 5540 | 14980 | 4937 | 14980 | 4728 | 812 |

Unused is the newly submitted speculative cohort not demanded by request end:
812/5540 = 14.657%. Repeated speculative admissions and carried speculative
first uses were zero; 64 preexisting warm-cache loads are tracked separately.
Demand joining existing speculative work does not create a second load.

| Mode | Predictor ms | Scheduler control ms | Mandatory admission host ms | Speculative admission host ms | Readiness host ms | Reader release host ms |
|---|---:|---:|---:|---:|---:|---:|
| A | 0 | 8.674 | 11211.126 | 0 | 5.700 | 86.586 |
| B | 0 | 8.944 | 2320.867 | 0 | 1169.106 | 343.021 |
| C | 40.551 | 259.084 | 7386.684 | 4345.486 | 5.830 | 82.770 |
| D | 40.038 | 260.111 | 1580.068 | 899.616 | 1151.956 | 344.230 |

These are medians of CPU brackets, not GPU durations. Predictor comprises feature
copy, preprocessing and projection. Async admission includes enqueue, bookkeeping
and possible selected-slot backpressure; readiness includes lifecycle polling
and stream-dependency submission. CPU `wait_event()` time is not GPU wait time.
Brackets can nest or overlap GPU work and must not be summed into an explanation
of end-to-end latency. Existing synchronous transfer host brackets are retained
in JSON; they also are not pure DMA duration.

Async B observed 3,498–3,516 READY and 10,861–10,879 in-flight demand observations;
D observed 5,800–5,813 READY and 8,564–8,577 in-flight observations. These include
fresh mandatory misses; they are NOT a split of cache hits. Per-request counts
and dependency acquisitions are saved.

### Missing measurements

With the heavier optional collector disabled, exact ready-cache-hit split,
origin-specific in-flight joins, peak outstanding transfers, FIFO backlog/bytes,
and precise async host-blocking/transfer-wait decomposition are unavailable.
They are explicitly null, not zero, in summaries. Pending transfers/readers at
drained reset are measured as zero. C4E's FIFO data cannot be substituted for
measurements of these C4F requests. No new CUDA synchronization was added for
measurement; preexisting drained reset/diagnostic/shutdown waits are excluded
from latency. Thus the benchmark meets its primary correctness/latency goals,
but does not fulfill every requested queue/transfer-timing measurement.

## Interpretation and limitations

Async reduced observed latency for both policies. Guided async did **not** beat
demand async: its median was 15.487 ms (+0.133%) higher, a near tie on this prompt.
The larger improvement from async in guided mode is consistent with its greater
synchronous transfer burden. It does not prove useful compute/DMA overlap or
FIFO stall causality. C4E's profiled observation of zero fused-expert overlap and
some other-kernel overlap is compatible with these results; those traces used a
different workload/instrumentation and are not latency measurements here.

Measured costs still include 4.194% extra loads, 812 unused speculative transfers,
roughly 260 ms guided scheduling control and 40 ms predictor host work per request.
These support extra transfer/bookkeeping overhead as bottleneck candidates.
There is no new causal evidence that mandatory work stalls behind speculation.
Async readiness/release CPU brackets are also sizable; lifecycle polling scans
slots at reservation, reuse, demand and acquisition. Profiling their CPU work
would help distinguish bookkeeping from waits before optimizing it.

One validation prompt, five repetitions, short outputs, no locked GPU clocks and
sequential sync/async startups limit generalization. Within-policy warm starts
match; across-policy starts differ. Always-on lifecycle bookkeeping remains a
measurement cost. No statistical significance, throughput improvement or broad
workload speedup is claimed.

Recommended next investigation, subject to approval: CPU lifecycle/event-query
cost attribution and a narrowly tested reduction in redundant pending-event
polling, preserving dependency ordering and policy. Replicate across validation
prompts before drawing general performance conclusions. FIFO priorities,
chunking or cancellation are not justified causally by this benchmark alone.
No C4G optimization was implemented.

## Reproduction and validation commands

CPU/offline only (safe without model startup):

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 \
  .venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/analyze_c4f.py experiments/async_comparison_c4f_v1
```

GPU reproduction requires a new output directory and approval; never overwrite
this run. Prepare then execute with the existing isolated environment:

```bash
.venv/bin/python -m residency.async_benchmark --prepare \
  --output-dir experiments/async_comparison_c4f_REPRO
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 \
  .venv-residency/bin/python -m residency.async_benchmark \
  --output-dir experiments/async_comparison_c4f_REPRO \
  > experiments/async_comparison_c4f_REPRO/driver.log 2>&1
```

Modified files: `residency/async_benchmark.py` (two-startup frozen harness),
`tests/test_async_benchmark.py` (CPU protocol/statistics tests),
`scripts/analyze_c4f.py` (offline audit), this report and the status entry in
`RESIDENCY.md`. The vLLM checkout and research execution implementation are unchanged.
