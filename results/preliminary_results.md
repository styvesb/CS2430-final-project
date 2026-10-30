# Verify-Pass Residency — Preliminary Results

## Experimental Setup

- Target: Qwen3-30B-A3B
- Draft: EAGLE-3
- Inference framework: vLLM 0.32.0
- Hardware: NVIDIA L40S (48 GB), AWS g6e.4xlarge
- Speculative tokens per proposal: 2
- MoE layers: 48
- Routed experts per layer: 128
- Selected experts per token: 8

## Dataset

- Requests: 11
- Aligned verification passes: 756
- Training: 607 passes across 9 requests
- Testing: 149 passes across 2 held-out requests
- Average distinct experts per layer per verification pass: 16.11
- Draft features: 2 × 2048 dimensions
- Target routing: 3 × 48 × 8
- Expert-demand labels: 48 × 128

## Expert-Demand Prediction

Metric: Fraction of distinct required experts included in the
top-K selected experts, aggregated across test passes and layers.

| Method | K=8 | K=16 | K=24 | K=32 |
|---|---:|---:|---:|---:|
| Frequency-only | 19.05% | 34.28% | 47.38% | 57.95% |
| Draft-only Ridge | 28.95% | 46.36% | 57.82% | 66.33% |
| History-only Ridge | 24.26% | 40.75% | 52.83% | 61.71% |
| Draft + History Ridge | 30.64% | 49.37% | 61.61% | 70.13% |
| Pass-level LRU | 27.70% | 52.04% | 65.44% | 75.10% |

## Prediction-Guided Residency

Metric: Pre-verification expert residency recall.

Replacement budgets are per layer per verification pass.

| Capacity | LRU | Hybrid-2 | Hybrid-4 | Hybrid-8 |
|---|---:|---:|---:|---:|
| 8 | 27.70% | 31.16% | 31.67% | 30.04% |
| 16 | 52.04% | 54.25% | 53.86% | 50.59% |
| 24 | 65.44% | 67.29% | 66.45% | 63.14% |
| 32 | 75.10% | 75.99% | 74.73% | 71.57% |

## Interpretation

Draft features outperform global expert-frequency predictions.
Combining draft features with previous-pass routing history
improves prediction over either feature source alone.

Limited prediction-guided replacement improves simulated
residency recall over LRU, while aggressive replacement can
reduce recall.

## Limitations

- Only 11 requests, with 2 held out for testing.
- Predictor hyperparameters and replacement budgets are not
  independently validated.
- Cache residency is simulated offline.
- Expert transfers, PCIe bandwidth, and predictor overhead
  are not included.
- Pass-level LRU uses an arbitrary within-pass access order.
- No end-to-end inference latency improvement has been demonstrated.

## Next Steps

1. Measure speculative transfers and demand misses avoided.
2. Develop a cost-aware expert residency policy.
3. Expand the dataset and evaluate additional held-out workloads.
4. Benchmark actual CPU–GPU expert transfers.
