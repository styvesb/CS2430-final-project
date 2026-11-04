# O3 — Oracle-K8 latency benchmark

## Outcome

Completed 2026-11-04 from project `b0fb381` / vLLM `144d22b`, with **one new
model startup**, 31 requests and 15 measured warm repetitions. The approved
correctness experiment was not repeated. Oracle-K8 was **5.005% faster than async
demand** and **5.083% faster than async Ridge** by median latency on this prompt.
This is a single-prompt observation, not a statistically established/general
speedup or a globally optimal latency bound.

| Async mode | Median ms | Mean ms | Sample SD ms | Min ms | Max ms |
|---|---:|---:|---:|---:|---:|
| Demand | 11671.456 | 11673.957 | 10.463 | 11664.111 | 11691.789 |
| Ridge | 11680.996 | 11682.772 | 6.515 | 11677.256 | 11694.061 |
| Oracle-K8 | 11087.274 | 11084.234 | 10.270 | 11073.455 | 11097.551 |

Individual milliseconds, repeat order 0–4 (none discarded):

- Demand: 11691.789, 11672.141, 11671.456, 11670.288, 11664.111.
- Ridge: 11694.061, 11677.256, 11680.148, 11681.401, 11680.996.
- Oracle: 11073.455, 11097.551, 11088.643, 11074.249, 11087.274.

Oracle speedup ratios: 1.05269× over demand, 1.05355× over Ridge. Ridge was
0.082% slower than demand, a near tie. Median TTFT was 1363.864 / 1363.896 /
1363.872 ms, respectively; decode-delivery time was 10307.815 / 10316.249 /
9723.399 ms. These are frontend streaming boundaries, not per-token GPU times.

## Protocol and correctness

Frozen C4F validation prompt `alpaca_002962`, Qwen3-30B-A3B plus existing EAGLE-3,
24 output tokens, temperature 0, seed 2430, BF16/eager/single GPU/request,
fixed two draft tokens, no adaptive verification/prefix caching, GPU utilization
0.5, model length 256, batch-token limit 128, CPU thread limits 4. Async transfers,
64 slots (603,979,776 bytes), K=8 and four-layer lookahead remain unchanged.
No ranking, routing, grouping, eviction or transfer-policy implementation changed.

The existing trace was preloaded at a drained RPC boundary before timing; no
recording or trace file I/O occurred during requests. One 12-token Ridge warmup
preceded five rounds of cold 24-token same-policy primers followed by drained
warm resets and measurements. Orders: demand/Ridge/oracle; Ridge/oracle/demand;
oracle/demand/Ridge; oracle/Ridge/demand; demand/oracle/Ridge. No retries.
Startup, resets, primers and diagnostic draining are excluded from measurements.
Warm-start expert sets were stable within modes, identical between demand and
oracle, and different for Ridge's policy-produced cache. The reset/primer recipe
was equivalent; contents were not forcibly made identical across all policies.

All 30 full-length requests matched the saved output tokens and speculation:
17 proposals, 34 proposed tokens, 16 verification events, 32 verified tokens,
7 accepted tokens. The 12-token warmup also matched the frozen C4F guided
warmup tokens/acceptance counts. Every oracle request aligned all **15 supported identities**
and all 48 layers, consumed the trace completely, and preserved exactly one
unsupported verification fallback plus one prefill fallback. Ridge also had
15 matching guided passes. The original failure confused 16 general verification
events with 15 supported identities; the CPU-repaired gate remains strict about
missing supported matches, divergence and extra fallbacks.

All accounting, CPU-pinned expert ownership, zero full-expert GPU parameter bytes
outside the pool, stable pool pointers, peak occupancy 64 and drained
transfers/readers/predecessors passed. Shutdown completed. No heavyweight CUDA
metrics/profiling were enabled. **211 CPU tests passed**, including six harness
tests; the post-run offline audit passed all 31 requests/15 measurements. These
checks establish correctness for this workload, not arbitrary-input full-model
numerical equivalence.

## Expert transfers and useful prefetches

Counts were identical across all five measurements per mode. Each transfer is
9 MiB; raw origin-specific byte counts are retained in per-request results.

| Mode | Mandatory | Speculative | Total | Cache hits | Evictions | Unique speculative used | Unused speculative |
|---|---:|---:|---:|---:|---:|---:|---:|
| Demand | 14377 | 0 | 14377 | 0 | 14377 | 0 | 0 |
| Ridge | 9440 | 5540 | 14980 | 4937 | 14980 | 4728 | 812 |
| Oracle-K8 | 8617 | 5531 | 14148 | 5760 | 14148 | 5531 | 0 |

Repeated speculative admissions and carried warm-load first uses were zero.
Counts above distinguish new load instances from repeated cache hits. Oracle
increased useful cache hits by **16.67% over Ridge** and eliminated its 812 unused
speculative loads. Its K8 selections cover 11,286/17,280 routed occurrences
(65.3125%) and 5,760/11,736 distinct layer-expert uses (49.08%) across the 15
supported passes. Perfect future information does not mean perfect K8 coverage.

Relative to demand, oracle reduced mandatory loads **40.064%**, total loads
**1.593%**, and median latency **5.005%** (584.182 ms). Relative to Ridge,
mandatory loads fell **8.718%**, total loads **5.554%**, and median latency
**5.083%** (593.722 ms). Mandatory-load reduction does not translate linearly into
latency reduction: speculative transfers still cost bandwidth/bookkeeping and
may affect readiness/queueing. This unprofiled benchmark does not establish the
causal contribution of FIFO stalls or actual compute/DMA overlap.

## Overhead and interpretation

Median CPU overhead brackets, milliseconds:

| Mode | Ridge feature copy + preprocessing + projection | Oracle lookup/ranking | Scheduler control |
|---|---:|---:|---:|
| Demand | 0 | 0 | 8.510 |
| Ridge | 40.531 | 0 | 258.157 |
| Oracle | 0 | 39.955 | 249.629 |

Both predictor brackets use CPU monotonic time and all work is included in E2E.
Their boundaries differ: Ridge includes feature D2H/preprocessing/projection
(including the unused terminal prediction), while oracle includes semantic
lookup/ranking/active-record copying for supported passes only. Per-layer oracle
routing checks are included in latency but not separately timed. Guided GPU
feature clones are unchanged for both modes. Ridge's host capture-enqueue bracket
was 0.682 ms; oracle cloning is not separately reported by the disabled observer.
These brackets are not GPU copy duration and should not be summed with nested
scheduler/admission times. The roughly 0.576 ms predictor-bracket difference is
small relative to the 593.722 ms oracle/Ridge E2E difference, but does not isolate
prediction quality causally from every implementation cost.

The result supports measurable headroom from better useful-expert selection in
this fixed system: Ridge did not beat demand, while future-informed K8 did.
An MLP could help if it improves useful selections without excessive inference
cost; this does not show that an MLP can achieve oracle quality or speedup.
Systems costs remain substantial (14,148 transfers and about 250 ms scheduler
control even with oracle information). Prediction improvement and systems
optimization are both plausible directions; no new optimization is implemented.
One prompt, five short repetitions, imperfectly balanced positions and unlocked
hardware clocks limit generalization. Broader conclusions require validation
on additional approved workloads, not tuning on the held-out test split.

## Artifacts and reproduction

`experiments/oracle_k8_v1/latency_v1/`: frozen manifest/provenance, executed
harness, CPU log, all requests/generations, statistics, comparisons, compact
per-request metrics, final audit and offline analysis script/log. Startup and
shutdown log: `experiments/oracle_k8_v1/latency_v1.log`. Earlier failure,
correctness evidence, reference trace and gate-repair artifacts remain unchanged.
Trace SHA-256: `2f31cc0c20eba839c5822e628e9a366dc0769b3d191bb1389926444695b93986`.

Approved one-startup command (completed; do not rerun into existing outputs):

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 \
.venv-residency/bin/python -m residency.oracle_benchmark --benchmark-only \
  --output-dir experiments/oracle_k8_v1 \
  > experiments/oracle_k8_v1/latency_v1.log 2>&1
```

Offline analysis only:

```bash
.venv/bin/python experiments/oracle_k8_v1/latency_v1/analyze_saved.py
```

Source changes are limited to the harness's benchmark-only path and stronger
per-request checks, its preflight regression test, and this report. vLLM remains
`144d22b`. No model weights, predictor, datasets, environment or experiment policy
changed. No Oracle-full, Belady, MLP, C4G or O4 implementation was started.
