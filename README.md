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

- `src/` — Data collection, dataset construction, predictors,
  baselines, and cache simulations.
- `patches/` — Modifications to vLLM for routing and draft-state capture.
- `results/` — Experimental measurements.
- `reports/` — Research progress report.

## Reproducing the Experiments

The experiments use Python 3.14, vLLM 0.32.0, PyTorch,
NumPy, and scikit-learn.

1. Set up a compatible vLLM environment and obtain the target
   and EAGLE-3 draft model weights.
2. Apply the instrumentation patches in `patches/` to the
   corresponding vLLM source files.
3. Run `src/collect_data.py` to generate routing and draft traces.
4. Run `src/build_dataset_v2.py` to align traces and construct
   expert-demand labels.
5. Run the training and evaluation scripts in `src/`.

**Note:** The scripts currently assume the original AWS project
directory layout. Paths may need adjustment when running from
this repository. The dataset and model weights are not included.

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
