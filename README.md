# Verify-Pass Residency

**Using the Speculative Draft to Decide Which Experts Stay on the GPU**

CS2430 — Advanced Computer Networks, Harvard University

## Overview

This project investigates whether hidden states produced by an EAGLE-3
speculative decoding model can predict which Mixture-of-Experts (MoE)
experts will be needed during the next target-model verification pass.

Our goal is to use these predictions to improve GPU expert residency
decisions, reducing unnecessary expert transfers between CPU and GPU.

## Experimental Setup

- **Target model:** Qwen3-30B-A3B
- **Draft model:** EAGLE-3
- **Inference framework:** vLLM 0.32.0
- **Hardware:** NVIDIA L40S (48 GB), AWS g6e.4xlarge
- **Speculative tokens:** 2 per proposal
- **MoE configuration:** 48 layers, 128 routed experts per layer, top-8 routing

## Implementation

We instrumented vLLM to capture:

1. EAGLE-3 draft hidden states before target verification.
2. Target-model expert-routing decisions, including rejected
   speculative candidates.
3. Causally aligned draft features and subsequent expert-demand labels.

Our dataset contains 756 aligned verification passes from 11 requests.

## Preliminary Results

We evaluate expert-demand prediction and simulated expert residency
using 149 verification passes from two held-out requests.

At a capacity of 16 experts per layer:

| Method | Expert recall |
|---|---:|
| Frequency-only | 34.28% |
| Draft-only Ridge | 46.36% |
| History-only Ridge | 40.75% |
| Draft + History Ridge | 49.37% |
| LRU | 52.04% |
| LRU + 2 prediction-guided replacements | 54.25% |

The combined predictor improves over either feature source alone.
Limited prediction-guided replacement also improves simulated
residency recall relative to LRU.

**These are offline simulation results, not demonstrated inference
latency or memory-transfer improvements.**

See [preliminary results](results/preliminary_results.md) for
complete measurements.

## Repository Structure

- `./` — Data collection, dataset construction, predictors,
  baselines, and cache simulations.
- `patches/` — Modifications to vLLM for routing and draft-state capture.
- `results/` — Experimental measurements.
- `reports/` — Research progress report.

## Reproducing the Experiments

For the frozen 500-prompt workload, use the [manifest-aware dataset pipeline](DATASET_PIPELINE.md).
The commands below describe the historical 11-request experiment. Current evaluation
scripts require frozen split metadata and default to validation; they refuse the
old request-only datasets rather than recreating the first-nine-request split.
The historical reported measurements have not been changed.

All commands below assume you are in the repository root, with a
compatible Python environment activated. The experiments were developed
using Python 3.14, vLLM 0.32.0, PyTorch, NumPy, and scikit-learn on an
NVIDIA L40S (48 GB).

The model weights and collected datasets are not included in this
repository. The scripts use paths relative to the repository root.

### 1. Set up the environment

Install vLLM 0.32.0 and scikit-learn in a compatible environment.
The exact PyTorch/CUDA installation depends on your GPU.

Obtain the Qwen3-30B-A3B target and compatible EAGLE-3 draft weights,
and arrange them as:

```text
models/
├── qwen3-target/
└── eagle3-draft/
```

```bash
cd ~/cs2430-project

# Download the Qwen3-30B-A3B target model
hf download Qwen/Qwen3-30B-A3B \
    --local-dir models/qwen3-target

# Download the EAGLE-3 draft model
hf download AngelSlim/Qwen3-a3B_eagle3 \
    --local-dir models/eagle3-draft
```

`collect_data.py` expects these paths and uses a single GPU,
30 GB of CPU offloading, and two speculative draft tokens per pass.

### 2. Apply the vLLM instrumentation patches

The patches are based on the official vLLM `v0.32.0` release.
They capture draft hidden states and target expert-routing decisions.

Run from the repository root:

```bash
export CS2430_TRACE_DIR="$(pwd)"

VLLM_DIR="$(python -c 'import vllm, pathlib; print(pathlib.Path(vllm.__file__).parent)')"

cd "$VLLM_DIR"
patch --dry-run -p1 < "$CS2430_TRACE_DIR/patches/worker.patch"
patch --dry-run -p1 < "$CS2430_TRACE_DIR/patches/speculator.patch"
patch -p1 < "$CS2430_TRACE_DIR/patches/worker.patch"
patch -p1 < "$CS2430_TRACE_DIR/patches/speculator.patch"
cd "$CS2430_TRACE_DIR"
```

If either dry-run check fails, verify that the installed vLLM
source matches version 0.32.0 and has not already been modified.

The patches write traces into `raw_routing/` and `draft_traces/`
under `CS2430_TRACE_DIR`. If the variable is unset, they use
the process's current working directory.

**Important:** These patches are for data collection, not a
complete online expert-residency implementation.

### 3. Collect draft and target traces

```bash
python collect_data.py
```

This runs ten prompts through the target model with EAGLE-3
speculative decoding. Patched vLLM writes:

- `draft_traces/draft_*.npz`: draft hidden states, proposed tokens,
  request IDs, and token positions.
- `raw_routing/step_*.npz`: target expert routing, input tokens,
  request IDs, and token positions.

The target routing traces include experts used for speculative
candidates, even when those candidates are subsequently rejected.

The current collector assumes one request per trace. Avoid mixing
traces from unrelated runs in the same directories.

### 4. Build the aligned expert-demand dataset

```bash
python build_dataset_v2.py
```

Output:

```text
datasets/eagle3_expert_demand_v2.npz
```

The script matches each draft proposal to its subsequent target
verification using request IDs, token positions, and token IDs.

The dataset contains:

| Field | Shape | Description |
|---|---|---|
| `X` | `(N, 2, 2048)` | Two draft hidden-state vectors |
| `Y` | `(N, 48, 128)` | Binary expert-demand labels |
| `routing` | `(N, 3, 48, 8)` | Target routing for three verification positions |
| `request_ids` | `(N,)` | Request identifiers |

The labels indicate whether each expert was needed anywhere
in the verification pass.

### 5. Build previous-pass history features

```bash
python build_history.py
```

Output:

```text
datasets/eagle3_expert_demand_with_history.npz
```

This adds a `history` array of shape `(N, 48, 128)`.
Each example receives the preceding verification pass's demand
mask from the same request. The first pass of each request
receives an all-zero mask.

### 6. Evaluate the frequency baseline

```bash
python evaluate_frequency.py
```

This ranks experts by their frequency in the training requests
and measures expert-demand recall at capacities 8, 16, 24,
and 32 experts per layer.

### 7. Train and evaluate the draft-only predictor

```bash
python train_linear.py
```

This trains a Ridge regression model using the draft hidden states
and reports expert-demand recall@K.

The model uses `alpha=100.0`, `solver="lsqr"`, and standardized
features. It is trained and evaluated in memory; the script
does not save model weights.

### 8. Evaluate pass-level LRU

```bash
python evaluate_lru_test.py
```

This evaluates a per-layer LRU residency policy on held-out
requests. Recall is measured **before** each verification pass,
and the cache is updated afterward.

### 9. Compare draft and history predictors

```bash
python compare_predictors.py
```

This compares three Ridge predictors:

- Draft hidden states only.
- Previous-pass expert-demand history only.
- Draft hidden states combined with history.

The reported experiment splits requests by sorted request ID,
using the first nine requests for training and the final two
for testing. It contains 607 training passes and 149 test passes.

### 10. Save predictions for the residency simulation

```bash
python save_predictions.py
```

Output:

```text
datasets/combined_predictions_test.npz
```

This stores the combined predictor's scores and the held-out
expert-demand labels for the hybrid residency experiment.

### 11. Evaluate prediction-guided LRU

```bash
python evaluate_hybrid.py
```

This evaluates LRU alone and hybrid policies that replace up
to 2, 4, or 8 resident experts per layer with higher-scoring
predicted experts before verification.

The simulation measures pre-pass expert-demand recall. It does
not model transfer latency, PCIe bandwidth, or predictor overhead.

### Script reference

| Script | Purpose |
|---|---|
| `collect_data.py` | Run speculative decoding and collect traces |
| `build_dataset_v2.py` | Align draft and target traces |
| `build_history.py` | Construct previous-pass demand features |
| `evaluate_frequency.py` | Frequency baseline |
| `train_linear.py` | Draft-only Ridge predictor |
| `evaluate_lru_test.py` | Held-out pass-level LRU baseline |
| `compare_predictors.py` | Compare draft, history, and combined predictors |
| `save_predictions.py` | Generate held-out prediction scores |
| `evaluate_hybrid.py` | Simulate prediction-guided LRU replacement |
| `test_eagle3.py` | Initial speculative decoding smoke test |
| `test_eagle3_baseline.py` | Earlier baseline smoke test |
| `build_dataset.py` | Earlier trace-alignment prototype |
| `baseline_lru.py` | Earlier token-level LRU experiment |
| `baseline_pass_lru.py` | Earlier pass-level LRU experiment |
| `patch_draft_capture.py` | Earlier instrumentation helper |

### Reproducibility notes

- The original reported dataset contains 756 aligned verification
  passes from 11 requests. The included collector currently runs
  ten prompts, so a fresh collection may not reproduce the exact
  reported sample counts or percentages.
- The train/test split is request-based, not a random pass split.
- The evaluation scripts assume at least eleven distinct requests.
- Models, raw traces, and generated datasets are excluded from Git.
- The current residency policies are evaluated offline. No
  end-to-end inference speedup has been established.

## Current Limitations

- Small evaluation dataset (11 requests).
- Offline expert-cache simulation.
- No measured end-to-end latency improvements.
- No accounting for speculative transfer costs.
- Predictor and replacement-budget selection require further validation.

## Next Steps

- Quantify additional transfers and avoided demand misses.
- Develop a transfer-cost-aware residency policy.
- Expand evaluation to more diverse workloads.
- Evaluate runtime overhead and actual expert movement.

## Experiment-specific trace collection

Our vLLM instrumentation patches support the `CS2430_TRACE_DIR`
environment variable, allowing each experiment to use separate traces.

Example:

    mkdir -p experiments/run_002
    export CS2430_TRACE_DIR="$PWD/experiments/run_002"
    python collect_data.py

Traces are saved under `experiments/run_002/draft_traces/`
and `experiments/run_002/raw_routing/`.

Build the aligned dataset:

    python build_dataset_v2.py --run-dir experiments/run_002

Output: `experiments/run_002/eagle3_expert_demand_v2.npz`.

Without `--run-dir`, the builder retains its original paths.

### Regression test

The updated builder reproduced the original dataset:
767 draft traces, 767 target traces, 756 matched verification
passes, and 11 skipped passes.

All four arrays (`X`, `Y`, `routing`, and `request_ids`)
were verified to be identical to the original dataset.

The environment variable must be exported before launching vLLM
so that its worker processes inherit the configuration.
