# C4E final report

C4E correctness, bounded instrumentation and saved-trace analysis passed. No new
GPU runs were needed during finalization. Baselines were project `74e777f`, vLLM
`8f444cc`; resumed work was preserved in checkpoint `7417bbc`. vLLM remains unchanged.
C4F is ready for planning with approval; no optimization or C4F run has begun.

## Validation

- **193 CPU tests passed**, including offline correlation/overlap, lifecycle,
  duplicate-marker suppression, FIFO counter, and bounded-history tests.
- The existing isolated CUDA suite passed A–J plus its diagnostic with metrics on.
- Fresh synchronous demand/guided references and async-at-construction demand/guided
  requests passed at 24 output tokens. Two separate profiler requests also passed.
- Every request had identical token IDs and speculation counts: 15 proposals,
  30 proposed tokens, 14 verifications / 28 verified tokens, 11 accepted tokens.
- All 48 layers executed. Expert parameters stayed on pinned CPU memory, with zero
  full expert GPU parameter bytes outside the fixed 64-slot **576 MiB** pool.
- Pointers were stable within each process (addresses cannot be compared across
  separate processes). Capacity, payload, transfer-origin, completion/use partitions
  and per-request cache counts passed saved-results audits. Pending transfers,
  readers and predecessors drained; normal passes and engine shutdown completed.

Artifacts: `experiments/async_instrumentation_c4e_v1/`; isolated suite:
`experiments/async_instrumentation_c4e_isolated_v1/`. Original C4C/C4D and profiler
probe artifacts are preserved. Captures were not repeated.

## Unprofiled instrumented correctness requests

| Mode | Mandatory loads | Speculative loads | Total loads | Unique used speculative | Unused speculative |
|---|---:|---:|---:|---:|---:|
| Demand | 12,687 | 0 | 12,687 | 0 | 0 |
| Guided | 8,836 | 4,800 | 13,636 | 3,678 | 1,122 |

Synchronous references and profiled requests had the same load/hit/eviction counts
as the corresponding async correctness requests. All 3,678 unique speculative uses
were observed READY at first demand; zero were first-demand-LOADING observations.
Repeated group hits do not count as additional useful speculative load instances.
Unused guided loads were 23.375% of speculative loads for this prompt.

Instrumented host enqueue totals were 1.524 s demand / 1.723 s guided; scheduler
control totals 7.85 ms / 228.27 ms. These are component observations with added
instrumentation, not benchmark request latencies. Event brackets (ms) were:

| Mode | Prerequisite bracket | Both-copy bracket | Compute-ready-wait bracket |
|---|---:|---:|---:|
| Demand | 77.366 | 8,981.887 | 5,187.103 |
| Guided | 79.848 | 9,655.177 | 5,029.430 |

Brackets include CPU issue gaps/idle time; they are NOT pure DMA or exact stalls.
Host-observed completion additionally includes polling delay. They cannot be
added to request time or used as proof of overlap.

## Actual CUDA activity

Nsight Systems was unavailable. torch.profiler/CUPTI captured actual GPU memcpy
and kernel activity. CPU annotation/launch correlation IDs linked every expert
projection copy; exact copy counts match two projections per submitted expert.
The trace reports expert copy stream **21**, fused-expert compute stream **7**.
Each capture linked 3,600 annotated expert-execution kernels.

| Capture | Actual expert copy events | Actual H2D duration sum | H2D/fused-expert overlap | H2D/other-kernel overlap |
|---|---:|---:|---:|---:|
| Demand | 25,374 | 8,939.378 ms | 0 ms | 0 ms |
| Guided mandatory | 17,672 | 6,226.600 ms | 0 ms | 0 ms |
| Guided speculative | 9,600 | 3,383.392 ms | 0 ms | 60.258 ms |

**No overlap with annotated fused-expert execution was observed.** Guided
speculative DMA overlapped actual attention, normalization, routing, cache-update
and dense GEMM kernels. Samples with names/timestamps/stream IDs are saved in
`guided_trace_details.json`. Those are model operations, but the unannotated
kernels cannot always be assigned to target versus draft. This is observed GPU
activity overlap, not an inference from CPU enqueue or CUDA-event brackets.
It does not demonstrate reduced request latency or a performance improvement.

One cudaDeviceSynchronize appears in each capture, 1.539 ms / 4.223 ms after the
last recorded GPU activity, consistent with profiler stop/finalization. No such
call was observed in the model-execution portion. Normal router/feature D2H waits,
per-expert stream dependencies and selected-slot backpressure remain; cleanup,
reset and shutdown conservatively drain. Backend metrics do not separately time
external reset globals or profiler finalization.

## FIFO observations

In normal instrumented guided execution, **5,124 / 8,836** mandatory submissions
observed earlier unfinished speculative transfers. Summed speculative backlog
snapshots were 144,124,674,048 bytes; this is NOT unique traffic. No transfers were
reprioritized or canceled. Same-stream FIFO necessarily orders those submissions
behind earlier speculative work, although individual predecessors may finish
between observation and enqueue.

Observed lifetime pending peaks were 25 loads in the demand snapshot and 28 by the
guided snapshot. All sampled normal pass begin/end depths were zero; no across-pass
queue accumulation was observed. These snapshots cannot exclude transient growth
inside a pass; the peaks cover observed interior outstanding work.

The profiled guided run observed only 1,341 mandatory-behind-speculative cases,
demonstrating profiler perturbation despite unchanged loading counts. Do not use
profiled timings/backlog frequencies as normal performance measurements.
Queue-delay sums and readiness brackets do not causally isolate FIFO stalls.
The FIFO plus current-layer misses plausibly explains why future prefetch copies
finish before expert kernels launch, but this remains a hypothesis. Whether
joining helps net request latency is not established.

## Review and remaining limits

Instrumentation is disabled by default. Load records are capped at 2*capacity,
readiness pairs at 2*capacity (extra samples are dropped/counted), and pass history
at 128. Events resolve only after completion queries; no hot-path synchronization
was added for measurement. No timing samples or CUDA errors were reported dropped/
failed in the saved per-request data. The duplicate API path was corrected to
avoid queuing unused markers; its negative path is CPU-tested and does not change
unique model submissions. Actual policy/routing/grouping code is unchanged except
optional instrumentation hooks; all tested mode load counts matched.

Missing granularity: backend readiness observations include newly loaded misses,
so they are not ready/in-flight CACHE-hit counts. Error counts are observed CUDA/
dispatch failures, not classified terminal DMA outcomes for a poisoned context.
"Used" means first demand reference; abort consumption requires separate care.
Pure GPU prerequisite/FIFO stall attribution, request-level causal benefit, timing
accuracy across other GPUs, instrumentation-off/on async latency, and multi-prompt
performance are untested. Exact raw DMA activity is available only in the captures.
No full-model numerical/logit equivalence or speedup claim is made.

## Reproduction and C4F recommendations

CPU-only reanalysis, with no model/GPU work:

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 \
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/analyze_async_overlap.py experiments/async_instrumentation_c4e_v1/async/demand_profile_trace.json --output experiments/async_instrumentation_c4e_v1/demand_overlap.json
.venv/bin/python scripts/analyze_async_overlap.py experiments/async_instrumentation_c4e_v1/async/guided_profile_trace.json --output experiments/async_instrumentation_c4e_v1/guided_overlap.json
.venv/bin/python scripts/extract_async_trace_details.py experiments/async_instrumentation_c4e_v1
.venv/bin/python scripts/validate_c4e_results.py experiments/async_instrumentation_c4e_v1
```

For C4F approval: first establish instrumentation-off paired latency/overhead on a
small controlled workload. Then test the FIFO/deadline hypothesis with narrowly
scoped queue-admission experiments, preserving correctness and memory budgets.
Do not infer benefit or select a policy from this single prompt/capture. No C4F
implementation, readmission guard, transfer priority, chunking, cancellation,
predictor change, benchmark sweep or new GPU startup was performed in finalization.
