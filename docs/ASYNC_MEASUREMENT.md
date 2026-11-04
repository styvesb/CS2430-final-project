# C4E async measurements (opt-in)

`VLLM_RESIDENCY_ASYNC_METRICS=1` enables bounded observations per backend.
Unset/0 creates no metric records or timing events. No selection, ranking, cache
capacity, grouping or transfer ordering is changed intentionally. More CPU/event
work can change real-time readiness and busy-slot observations; instrumented
requests are correctness/diagnostic runs, not benchmark latency samples.

## Definitions and limits

- Requests count calls to backend.load, including duplicates. Mandatory demand
  joining speculative work normally calls demand/acquire, not load; it never
  increments mandatory submissions. C4D cache counters retain their meanings.
- Origin submitted/completed counters count one immutable load ID; completions
  require its ready event to query complete. Exceptions poison the backend;
  cuda_failures counts the first observed CUDA/dispatch error, not a successful
  failed-DMA completion. Uncertain submissions remain outstanding. These failure
  observations must not be added as terminal completions to partition totals.
- Ready/in-flight hits describe lifecycle readiness at demand. First speculative
  demand is counted once per load as ready or pending; repeated group uses do
  not create another useful speculative load. Evicted never-used and resident
  never-used are separate. Warm carried loads retain original IDs/origins.
- Logical evictions include explicit cold/reset removals as well as admissions;
  per-request start snapshots are taken AFTER drained resets to exclude them.
- Peak pending / queue depth is the observed outstanding transfer-load count,
  NOT CUDA driver queue commands or copy-engine occupancy. Bytes use real slot
  payload. Peaks are lifetime high-water marks; subtracting peaks is invalid.
- Mandatory-behind-speculative counts submissions with earlier observed unfinished
  speculative transfers in the single FIFO. speculative_bytes_ahead_sum sums
  backlog snapshots, not unique bytes transferred. Completion can happen between
  observations, so this is an observed backlog association, not proof of delay.
- CPU scheduler control/ranking and admission timers are existing host clocks.
  enqueue_cpu_ns is nested within admission timing, not additive. CPU wait_event
  duration is NOT GPU waiting. Explicit boundary synchronizations and selected
  predecessor host backpressure have distinct host timers.
- GPU prerequisite bracket spans stream markers before reuse dependencies and
  before copies. GPU copy bracket spans both copies, including possible host
  issue gaps. Compute-ready-wait bracket spans markers around stream.wait_event,
  including possible issue gaps. These are GPU elapsed BRACKETS, not pure DMA or
  exact hardware stall durations. Timing resolves only when end events complete.
- Submission-to-observed-completion is a HOST upper bound including poll delay,
  not an exact GPU completion timestamp. Exact DMA duration and overlap require
  actual CUDA activity traces. Correlation alone does not prove a counterfactual
  stall or benefit from joining a speculative load.

Transfer metric records retain at most 2*capacity loads; completed evicted records
are aggregated and discarded. Readiness timing pairs retain at most 2*capacity;
when full, samples are dropped and counted, never admission-blocked. There is no
per-request unbounded history. Debug CUDA profiler buffers are separate, explicitly
bounded by the short capture workload and are not used in normal requests.

## Profiler and correctness plan

Nsight Systems is unavailable on this host. A CUDA profiler capability probe
confirmed a real kernel activity using torch.profiler/CUPTI. The fallback captures
actual CUDA copy and kernel activity, separately for demand/guided async requests.
Optional `vpr.*` CPU annotations label copy calls and MoE launches. Hardware copy
activity must be linked through launch correlation IDs and stream IDs; event
bracket intersections alone are insufficient. Profiler captures are separate
requests from normal correctness and must never be used as normal latency data.

C4E correctness uses a fresh sync process (24-token demand and guided references)
and a fresh async-at-construction process (24-token demand and guided), followed
by two profiler-instrumented requests. One GPU, BF16 eager, fixed two draft tokens,
64 slots / 576 MiB, K=8, same prompt/seed/weights/thread limits. No benchmarks,
priority scheduling, chunking or cancellation. Old artifacts remain preserved.

## Final review clarifications

`ready_hits` / `in_flight_hits` are backend **demand readiness observations**,
including newly loaded mandatory misses. They are not a partition of cache hits.
Use the existing cache counters for actual hits/misses. The exact ready/loading
split of cache hits alone was not captured. First speculative demand observations
count unique load instances, not repeated hits; "used" means demanded, rather than
independently confirming successful kernel consumption on an aborted run.

The final CPU-reviewed correction skips creation of a CUDA marker for duplicate
load requests. Duplicate requests still count, preserve the existing identity,
and enqueue no new transfer or timing marker. The saved model requests used unique
load submissions; this correction affects the direct duplicate API path only.

Profiler traces contain one cudaDeviceSynchronize each, after the last recorded
GPU activity, consistent with profiler finalization. No in-request device-wide
sync was observed. External comparison-reset global waits and profiler start/stop
are not timed by the backend host counters; stream-drain timers cover expert work.

Nsight is unavailable; all activity conclusions use saved torch.profiler/CUPTI
hardware events. GPU brackets and host-observed completion remain estimates of
particular components. Pure prerequisite/FIFO stall attribution and counterfactual
benefit from speculative joining are unavailable without further experiments.
Do not interpret a sum of per-copy queue delays as request wall time.
