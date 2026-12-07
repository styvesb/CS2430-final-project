# Stage 3: SPICE vs. VPR (our approach), validation split

Date: 2026-11-29/30. Replays ran on the instance's CPU, code at commit `136acb0`.

**Inputs:**
- SPICE predictions `experiments/spice_predictions_validation_v1.npz` (SHA-256 `96e1d820…acbf346`), from the step-12,000 checkpoint.
- Our Ridge and MLP heads trained on all 1,463 training requests; Ridge reproduces the recorded 0.4346 exactly.

**Scored on all 5,409 validation passes (75 requests), against vLLM's recorded routing.**

**Outputs:** `experiments/spice_phase2_validation_v1/`, `spice_phase2_frozen_validation_v1/` (ablation), `spice_phase2_equalmem_validation_v1/`.

## 1. Prediction accuracy (layers 6–47)

| Predictor | When it predicts | Recall@8 | Recall@16 | Occurrence@8 |
|---|---|---:|---:|---:|
| Oracle (true top 8) | — | 0.498 | 0.933 | 0.663 |
| **SPICE**, 1 layer ahead | During the pass | **0.491** | 0.812 | 0.629 |
| **SPICE**, 6 layers ahead | During the pass | 0.479 | 0.781 | 0.610 |
| Ridge (ours) | Before the pass | 0.440 | 0.708 | 0.532 |
| MLP (ours) | Before the pass | 0.439 | 0.704 | 0.533 |
| Routing-only SPICE-style, 1 ahead (Phase 0) | During the pass | 0.408 | 0.663 | 0.497 |
| Previous pass | Before the pass | 0.328 | 0.517 | 0.415 |

SPICE is the most accurate real predictor, close to the oracle on Recall@8. It starts from the target's true internal state mid-pass, while our heads only see the draft model before the pass.

## 2. Cache replay: modeled transfer time relative to loading on demand

Lower is better; below 1.00 beats loading on demand. SPICE is shown with its best setting: minimum depth 1. The confidence threshold τ (0.5, 0.7 or 0.9) made no difference.

| Policy | 8 slots | 64 slots | 256 slots* |
|---|---:|---:|---:|
| Oracle | 1.030 | 0.927 | 0.853 |
| **Ridge (ours)** | 1.153 | **0.983** | **0.912** |
| MLP (ours) | 1.156 | 0.985 | 0.915 |
| SPICE, same slot count | 1.132 | 0.981 | 0.975 |
| MLP + SPICE, same slot count | 1.130 | 0.970 | 0.955 |
| **SPICE, equal memory** (21 / 213 slots) | — | **1.152** | **0.975** |
| MLP + SPICE, equal memory | — | 1.140 | 0.955 |
| Previous pass | 1.203 | 1.103 | 0.980 |

\*256 slots (and 21 and 213) use cost coefficients extrapolated from the 64-slot fit.

**Equal memory:** SPICE's learned stand-ins need ~406 MB of GPU memory in BF16, which is 43 expert slots. Our heads run on the CPU. So with the same GPU memory, SPICE gets 64 − 43 = 21 slots where we get 64, and 213 where we get 256.

| Prefetch behaviour | Ridge, 64 slots | SPICE, 64 slots | Ridge, 256 slots | SPICE, 256 slots |
|---|---:|---:|---:|---:|
| Prefetches per pass | 369 | 404 | 306 | 403 |
| Share of prefetches used | 0.885 | 0.924 | 0.881 | 0.935 |
| Misses avoided per prefetch (break-even 0.88) | 0.92 | 0.92 | **1.11** | 0.94 |

## 3. Other measurements

- **SPICE's own compute:** **4.6 ms per layer** when predicting 1 layer ahead, 12.0 ms for 6 ahead (one pass, L40S, unoptimised PyTorch). A live system runs it at every layer, about 0.2 s per pass, while modeled transfer time is about 0.55 s per pass. **This is not included in the times above.** Our heads cost 0.26–2.5 ms per pass, once, on the CPU.
- **Look-ahead in practice:** SPICE's confidence (the probability mass on its top 8, averaged over the 3 tokens) is almost always below 0.5. So its adaptive depth stays at the minimum, and looking 2 layers ahead cost more than it saved. SPICE effectively predicts **one layer ahead**.
- **Ablation, trained parts switched off** (frozen real attention and routers only):

  | | 1 ahead | 6 ahead | Time vs. demand, 64 slots | Time vs. demand, 256 slots |
  |---|---:|---:|---:|---:|
  | Trained | 0.491 | 0.479 | 0.981 | 0.975 |
  | Frozen only | 0.493 | 0.471 | 0.980 | 0.974 |

  Recall@8 is the first two columns. Training changes almost nothing: SPICE's accuracy comes from starting at the true state and using the real attention and routers.

## 4. Findings

1. **SPICE predicts better but schedules no better.** Its accuracy advantage over our heads (+0.05 Recall@8) turns into at most a 0.2-point gain in modeled time at 64 slots with the same slot count (0.981 vs 0.983). It loses at 256 slots (0.975 vs 0.912).
2. **At equal GPU memory, our approach wins at both budgets:** 0.983 vs 1.152 at 64 slots, and 0.912 vs 0.975 at 256.
3. **Why lead time matters:** VPR plans the whole pass up front, so experts it predicted stay protected and are often still resident. At 256 slots Ridge needs 24% fewer prefetches than SPICE, and each avoids 1.11 misses. SPICE decides one layer at a time, one layer ahead.
4. **Combining helps slightly with spare memory:** MLP before the pass plus SPICE inside it gives the best non-oracle result at 64 slots with the same slot count (0.970). It loses at equal memory.
5. **Nobody, including the oracle, beats demand loading at 8 slots.**

## Caveats

- **Latency is modeled from load counts,** with the midterm's cost fit. There is no copy/compute overlap, so SPICE's one-layer lead time is never penalised for arriving late, which favours SPICE. SPICE's compute time is also not counted, which favours SPICE again.
- **Training data differs:** SPICE trained on 400 training requests, our heads on 1,463. The ablation suggests more data would change little.
- **Validation only:** both sides' settings were chosen on validation. The test split is still unused.
- **Recomputed targets:** SPICE's states come from our bf16 rerun, which matches vLLM's recorded routing on 98.1% of expert picks.
