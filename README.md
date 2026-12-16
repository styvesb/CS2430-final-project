# Verify-Pass Residency

**Using the speculative draft to decide which MoE experts stay on the GPU**

CS2430, Harvard University

Qwen3-30B-A3B (48 MoE layers × 128 experts, top-8) does not fit on one 48 GB L40S. Its experts therefore live in
pinned CPU memory and are copied into a bounded pool of GPU slots when needed. With EAGLE-3 speculative decoding, the
draft runs before every target verification pass. We use the draft's hidden states to decide which experts to
prefetch and which to evict.

**Final report:** [reports/final/build/main.pdf](reports/final/build/main.pdf).
**Start here:** [docs/PROJECT_SUMMARY.md](docs/PROJECT_SUMMARY.md) has the full picture (setup, how to run
everything, what was tested and what was found).

## Main result

Our policy combines a draft head, calibrated admission and learned draft-informed eviction. Measured live on one
L40S at batch size 1, its latency relative to the default (demand loading + LRU) is:

- **0.712×** at 10% of experts (614 slots) on the benchmark prompts, i.e. 28.8% faster;
- **0.658×** on held-out test prompts.

It is faster than the default at every cache size up to 32% and ties at 48%. Most of the gain comes from a better
eviction rule that needs no draft (ENU). The draft adds 3–6% on top, through admission and learned eviction. A
same-session control without the draft is not faster. Details:
[final_sweep.md](docs/results/final_sweep.md) and [live_learned_eviction.md](docs/results/live_learned_eviction.md).

## Repository layout

| Path | Contents |
|---|---|
| `residency/` | Runtime: expert cache, pass scheduler, admission (`adaptive.py`), live predictors, oracle/Belady, correctness checks |
| `benchmarks/` | Live runner (`capacity_experiment.py`, used for every live result) and sweep analysis |
| `baselines/policy/` | Our policy's eviction models (learned draft-informed eviction), replay suites, live analysis |
| `baselines/spice/`, `baselines/moeinf/`, `baselines/history/` | Reimplemented baselines: SPICE, MoE-Infinity-style, history/previous-pass predictors |
| `prediction/` | Draft-head training and the data-scaling study |
| `artifacts/` | Small trained artifacts used by the live scripts (see `artifacts/README.md`) |
| `scripts/run/` | Live run scripts and the frozen admission-policy file |
| `scripts/` | Environment setup, collection launcher, source validation, midterm evidence package |
| `collect_workload.py`, `collection_safety.py`, `build_dataset_v2.py`, `build_history.py`, `merge_vpr_dataset.py`, `dataset_utils.py` | Trace collection and dataset construction. These stay at the root because the collected data records their paths and hashes |
| `prompts/` | Frozen workloads, splits, and the scripts that built and validate them |
| `patches/`, `runtime/vllm` | vLLM patches and the vLLM fork with CPU-backed experts (submodule) |
| `reports/` | Final report (`final/`), midterm report (`midterm/`), related-work table |
| `docs/` | [Project summary](docs/PROJECT_SUMMARY.md), how-to guides ([runtime](docs/runtime.md), [collection](docs/collection.md), [dataset](docs/dataset.md), [workloads](docs/workloads.md), [SPICE](docs/spice.md)), design notes (`design/`), result write-ups (`results/`) |
| `figures/` | Presentation figures and `make_figures.py` |
| `tests/` | CPU unit tests |

Model weights, traces, datasets and run outputs (`models/`, `experiments/`, `bottleneck_study/`) are not in Git.

## Running

GPU work runs on the AWS instance with the patched runtime. Setup and every run command are in
[docs/PROJECT_SUMMARY.md](docs/PROJECT_SUMMARY.md#1-quick-reference); the runtime is described in
[docs/runtime.md](docs/runtime.md). CPU tests:

```bash
PYTHONPATH=.:benchmarks python -m pytest tests
```

Some tests skip or fail without the model files, the `runtime/vllm` submodule or the instance's data.
