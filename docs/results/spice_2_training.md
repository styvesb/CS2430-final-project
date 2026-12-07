# Stage 2: training the SPICE draft

Date: 2026-11-29. Same instance (1× L40S). Code at commit `136acb0`.

**Command:** `python -m baselines.spice.train --states experiments/spice_states_v1 --model-dir <model> --output experiments/spice_draft_v1`, all defaults:

| Setting | Value |
|---|---|
| Steps | 20,000 |
| Batch | up to 32 passes from one training request, one random anchor layer |
| Rollout | anchor layer + 6 layers ahead (l_max = 6) |
| Optimizer | AdamW, lr 1e-3, gradient clipping 1.0 |
| LoRE | rank 16 |
| History | GRU, 64-dimensional |
| Loss | route KL + 0.1 × relative alignment MSE |
| Seed | 2430 |

- **Data:** 400 training requests (from Stage 1); validation sample of 40 validation requests × 1 random anchor each, fixed by seed.
- **Model selection:** best mean validation Recall@8 over horizons 1–6, as was done for our own heads.

**Run time:** 24 minutes (about 70 ms per step).

**Output:** `experiments/spice_draft_v1/best.pt` (812 MB of fp32 trainable weights, SHA-256 `18b148b4…c42c26d`), `history.json`, `config.json`.

## Results (validation sample; scored against our recomputed routing)

| Step | Train KL | Train align | Val KL | Val Recall@8 (mean of 1–6 ahead) |
|---:|---:|---:|---:|---:|
| 1,000 | 0.023 | 0.111 | 0.023 | 0.491 |
| 5,000 | 0.033 | 0.144 | 0.033 | 0.485 |
| 12,000 (best) | 0.023 | 0.117 | 0.023 | **0.491** |
| 20,000 | 0.025 | 0.127 | 0.025 | 0.490 |

**Best checkpoint (step 12,000), Recall@8 by layers ahead:**

| 1 | 2 | 3 | 4 | 5 | 6 |
|---:|---:|---:|---:|---:|---:|
| 0.495 | 0.493 | 0.496 | 0.493 | 0.489 | 0.480 |

For scale: about 16 distinct experts are needed per layer of a pass, so even perfect top-8 knowledge reaches only about 0.50 (validation oracle 0.498). Our Ridge head reaches 0.44 and the routing-only SPICE-style predictor 0.38–0.41 (Phase 0, scored against vLLM routing).

## Observations

- **Accuracy is near the ceiling, even 6 layers ahead,** because SPICE starts from the target's true state mid-pass, while our heads only see the draft model before the pass.
- **Training did not improve results after step 1,000.** The losses fluctuate without a trend, and the alignment loss does not decrease. Most of the accuracy likely comes from the frozen real attention and routers, not the trained parts.
  - A cheap check (not yet run): the same rollout with the trained parts switched off.
  - The flat curve may also mean the learning rate is too high. lr and steps were our choice; SPICE's training script was not available.
- **These numbers are a 40-request sample scored against our own recomputed routing.** The definitive numbers (all validation passes, scored against vLLM's recorded routing) are in Stage 3.
