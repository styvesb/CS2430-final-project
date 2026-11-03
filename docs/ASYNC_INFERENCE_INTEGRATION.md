# C4D integration and progress review

Async is opt-in through VLLM_RESIDENCY_TRANSFER_MODE=async at model construction.
Sync defaults are unchanged. The real cache retains LOADING mappings immediately;
scheduler selection, protection, rankings, K and token grouping remain unchanged.
Acquisition queues per-expert compute waits. Release records reader completion
after the kernel and cloned output, then clears logical scheduler locks.

## Dependency DAG and mandatory progress

A selected victim is kept. All old readers must have released and recorded their
completion events before logical eviction. Atomic logical eviction with deferred
reaping preserves the retiring handle even when CUDA finishes immediately. The
successor transfer waits only on recorded old writes/readers, then copies both
projections and records ready. Compute waits for that ready before launching.
No transfer waits for future, unrecorded compute. A demand group fits capacity;
its entire required set is locked before loading, so admissions cannot evict its
own mappings. Old reader completions were enqueued before these admissions.

At the two-generation bound, speculative admission skips that selected slot
without a host wait or alternate victim. Mandatory admission waits only on that
slot's predecessor's established events, polls it away, and reuses the SAME
selected slot. This backpressure is bounded by previously submitted work: no
reader can depend on transfers enqueued after its release. Single transfer FIFO
may place mandatory copies behind unrelated speculative copies (head-of-line
blocking), but no priority/chunking policy is added. No performance benefit is
claimed.

Normal async load/acquire/release and layer/pass completion replace device fences
with events. Router-ID CPU readback remains a host readiness wait. Abort, runner
errors/removal, comparison cold resets/mode changes and shutdown conservatively
drain before clearing mappings or counters. Transfer payload counters count
successful enqueues, not DMA completion; async lifecycle exposes completion and
pending partitions separately. Existing blocking-copy timing fields are sync-only.
The host admission/readiness timers in async mode measure enqueue/bookkeeping,
NOT transfer duration. No new synchronization is introduced to time CUDA work.

## Validation and reproduction

187 CPU tests passed, including scheduler/cache/grouping across multiple passes,
wrong predictions, unions exceeding capacity, kernel-error cleanup, idempotent
repeated ensure ownership, and selected-predecessor backpressure/progress.
C4D real-model results: `experiments/async_inference_c4d_v1/report.md` and
`verification.json` (ignored artifacts). One model load produced two synchronous
references and demand/guided async requests, all at 64 slots. Output token IDs,
acceptance and per-request load/hit/eviction counts matched. All 48 layers executed,
fixed pointers and 576 MiB payload were verified, and no routed expert GPU parameter
copy existed outside the cache. Normal pass and engine cleanup completed.

Reproduce with an unused output directory (requires GPU approval):

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 \
.venv-residency/bin/python -m residency.async_inference_smoke \
  --output-dir experiments/async_inference_c4d_reproduction
```

The smoke attaches async at a drained cold request boundary to reuse the same
loaded weights for references. Environment activation from model construction is
implemented but startup profiling in that mode was not separately GPU-tested.
Full-model token equivalence is established only for this short prompt; numerical
logit equivalence, performance and useful overlap are not established.
