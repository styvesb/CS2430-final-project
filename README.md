# Verify-Pass Residency

**Using the speculative draft to decide which experts stay on the GPU**

CS2430, Harvard University

## Overview

Qwen3-30B-A3B (48 MoE layers × 128 experts, top-8) does not fit on one 48 GB L40S, so most
experts live in CPU memory and are copied to a bounded pool of GPU slots when needed. With
EAGLE-3 speculative decoding, the draft model runs before each target verification pass.
Verify-Pass Residency (VPR) uses the draft's hidden states to predict which experts the
whole next pass will need, in every layer, and prefetches them into the slot pool.

We compare VPR's predictor heads (Ridge and MLP) with loading on demand, the previous pass's
experts, a ground-truth oracle, and a reimplementation of SPICE (a target-side, layer-ahead
predictor). The comparison covers offline prediction, a CPU replay of the real scheduler, and
live latency in vLLM.

## Setup

- **Target:** Qwen3-30B-A3B (`models/qwen3-target`). **Draft:** EAGLE-3 (`models/eagle3-draft`), 2 draft tokens per pass.
- **Runtime:** vLLM 0.32.0 with our patches (`runtime/vllm` submodule, `patches/cpu_expert_loading/`).
- **Hardware:** AWS g6e instance, one NVIDIA L40S (48 GB).
- **Data:** the merged dataset `experiments/vpr_merged_20261106_v1`: 1,613 requests and 114,172 verification
  passes. Requests are split by prompt and topic family into 1,463 train, 75 validation and 75 test.

## Main results

| Result | Where |
|---|---|
| Offline Recall@8, validation, layers 6–47: Ridge 0.440, MLP 0.439, SPICE 0.491, oracle 0.498, previous pass 0.328 | [spice_3_comparison.md](docs/results/spice_3_comparison.md) |
| Live midterm benchmark, 64 slots: MLP prefetch 1.009× the latency of loading on demand, oracle 0.955× | [reports/midterm](reports/midterm/main.pdf) |
| Live cache-size sweep: prediction helps only for mid-sized caches (best MLP 0.852×, oracle 0.766×) | [bottleneck_study.md](docs/results/bottleneck_study.md) |
| Replay with modeled time, equal GPU memory: VPR beats SPICE (256 slots: Ridge 0.912, MLP 0.915, SPICE 0.975) | [spice_3_comparison.md](docs/results/spice_3_comparison.md) |

A prefetch costs about 88% of a miss (0.629 vs. 0.709 ms), so a predictor pays off only if
most of its prefetches get used. Replay numbers are modeled from copy counts. Live numbers are measured.

## Repository layout

| Path | Contents |
|---|---|
| `residency/` | Runtime: expert cache, pass scheduler, predictor wrappers, live system benchmark, oracle/Belady, correctness checks, tracing |
| `prediction/` | Predictor training and data-scaling study (Ridge, MLP); Ridge export for the runtime |
| `baselines/spice/` | SPICE reimplementation and the trace-replay comparison |
| `benchmarks/` | Live cache-size runner and analysis scripts from the bottleneck study |
| `collect_workload.py`, `collection_safety.py`, `build_dataset_v2.py`, `build_history.py`, `merge_vpr_dataset.py`, `dataset_utils.py` | Trace collection and aligned dataset construction. These stay at the root: the collected data records their paths and hashes |
| `prompts/` | Frozen workloads and the scripts that built and validate them |
| `patches/` | vLLM patches: trace capture (`speculator.patch`, `worker.patch`) and the CPU-backed expert runtime (`runtime/vllm` submodule) |
| `scripts/` | Environment setup, collection launcher, source validation, midterm evidence package |
| `tests/` | CPU unit tests |
| `figures/` | Presentation figures and `make_figures.py` |
| `reports/` | Midterm report (LaTeX, PDF) and related-work table |
| `docs/` | How-to guides ([runtime](docs/runtime.md), [collection](docs/collection.md), [dataset](docs/dataset.md), [workloads](docs/workloads.md), [SPICE](docs/spice.md)), design notes in `docs/design/`, result reports in `docs/results/` |

Model weights, traces, datasets, trained heads and run outputs (`models/`, `experiments/`,
`bottleneck_study/`) are not in Git.

## Running

GPU work (collection, live benchmarks, SPICE state collection and training) runs on the instance and
needs the patched runtime; see [docs/runtime.md](docs/runtime.md) and [docs/collection.md](docs/collection.md). Model
weights:

```bash
hf download Qwen/Qwen3-30B-A3B --local-dir models/qwen3-target
hf download AngelSlim/Qwen3-a3B_eagle3 --local-dir models/eagle3-draft
```

CPU tests (some skip or fail without the `runtime/vllm` submodule, the GPU or the instance's data):

```bash
python -m pytest tests
```
