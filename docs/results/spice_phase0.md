# SPICE-style baseline — Phase 0 report

Validation split only · CPU trace replay · latency modeled, not measured
Run: `experiments/spice_phase0_validation_v1/` (config, dataset and checkpoint hashes in `config.json`)

## Question

Our system (Verify-Pass Residency, VPR) predicts the experts for **all 48 layers
before a verification pass**, from EAGLE-3 draft hidden states. SPICE predicts
**layer by layer from the target itself**: after layer *a* routes, it predicts
layers *a+1 … a+6* and stops early when its confidence drops. Phase 0 asks
which approach makes better prefetch decisions on our model, data, scheduler
and cache, using only CPU and existing traces.

## Method

**Data.** Recorded Qwen3-30B-A3B routing from the EAGLE-3 runs
(`vpr_merged_20261106_v1`, SHA-256 `fea5ca29…`): for each verification pass,
the 8 experts chosen by each of the 3 tokens at each of the 48 layers. Fitting
uses the training split (103,388 passes); results are on validation (75
requests, 5,409 passes). The test split is untouched.

**Why replay is valid.** Every policy is exact: residency never changes which
experts the model routes to, only whether they must be loaded first. So the
recorded routing is the same under every policy, and only load counts differ.

**Predictors.**

| Name | Side | What it does |
|---|---|---|
| `ridge`, `mlp` | Draft (ours) | Frozen heads from the scaling study, trained on all 1,463 training requests; re-evaluating them here gives the same validation Recall@8 the study recorded (Ridge 0.4346), confirming the pipeline matches |
| `spice_transition` | Target | SPICE-style, **routing only**: per-(layer, horizon) ridge map from the experts chosen at layer *a* to those at *a+h*; SPICE's adaptive depth (l_min = 2, l_max = 6, τ = 0.7); re-anchors every layer |
| `mlp+transition` | Both | Draft scores at pass start, replaced by target-side rows inside the confident horizon |
| `spice_repeat` | Target | SPICE's code baseline: reuse layer *a*'s expert IDs for later layers |
| `previous_pass` | — | Same layer of the previous verification pass (recency baseline) |
| `prior` | — | Most frequent experts per layer |
| `oracle` | — | Ground-truth top-8 per layer |
| `demand` | — | No prediction; load on miss |

**Cache replay.** Every pass runs through the **live** `ResidencyScheduler`
and `ExpertCache` code over placeholder tensors. All policies share the same
rules: protect the top 8 per layer, 4-layer lookahead, deadline-then-score
admission, LRU eviction. A unit test checks that the replay produces exactly
the same counts as the live `execute_routed` path. Counts become time through
the midterm's fitted cost model (about 0.71 ms per demand miss and 0.63 ms per
prefetch; the 256-slot run reuses the 64-slot coefficients).

## Results

### Prediction accuracy (layers 6–47)

| Predictor | Recall@8 | Recall@16 | Occ@8 |
|---|---:|---:|---:|
| Oracle | 0.498 | 0.932 | 0.663 |
| Ridge (ours) | 0.440 | 0.708 | 0.532 |
| MLP (ours) | 0.439 | 0.704 | 0.533 |
| SPICE-style, 1 layer ahead | 0.407 | 0.662 | 0.497 |
| SPICE-style, 3 layers ahead | 0.396 | 0.643 | 0.479 |
| SPICE-style, 6 layers ahead | 0.380 | 0.615 | 0.455 |
| Previous pass | 0.328 | 0.516 | 0.415 |
| Layer prior | 0.155 | 0.293 | 0.174 |
| Anchor-repeat | 0.079 | 0.142 | 0.079 |

Random top-8 gives 0.0625.

### Cache replay: modeled transfer time relative to demand loading

Lower is better; values below 1.00 beat loading on demand.

| Policy | 8 slots | 64 slots | 256 slots* |
|---|---:|---:|---:|
| Oracle | 1.030 | **0.927** | **0.853** |
| Ridge (ours) | 1.153 | **0.983** | **0.912** |
| MLP (ours) | 1.156 | **0.985** | **0.915** |
| Previous pass | 1.203 | 1.103 | **0.980** |
| MLP + transition | 1.188 | 1.180 | 1.077 |
| SPICE-style transition | 1.191 | 1.183 | 1.096 |
| Layer prior | 1.331 | 1.266 | 1.208 |
| Anchor-repeat | 1.374 | 2.482 | 2.230 |

Demand loading costs 603 ms per pass at 8 slots and 556 ms at 64 or more.
\*Coefficients extrapolated from the 64-slot fit.

| 64 slots | Prefetches used | Misses avoided per prefetch (break-even 0.88) |
|---|---:|---:|
| Oracle | 100% | 1.04 |
| Ridge | 89% | 0.92 |
| SPICE-style transition | 62% | 0.62 |
| Previous pass | 64% | 0.67 |

### Tuning the SPICE side (`experiments/spice_phase0_sweep_validation_v1/`)

Swept τ ∈ {0.3, 0.5, 0.7} × l_min ∈ {1, 2, 4} × re-anchoring ∈ {replace
(published), union (keep earlier anchors' selections, so issued prefetches
are never abandoned)} at 64 and 256 slots; demand and Ridge rerun alongside.
Run on the code after merging `origin/andrew`; the published setting and
Ridge reproduce the v1 numbers exactly (1.183 / 1.096 and 0.983 / 0.912).

| Modeled time vs demand | 64 slots | 256 slots |
|---|---:|---:|
| Ridge (ours) | **0.983** | **0.912** |
| Best SPICE-style: τ = 0.7, l_min = 1 (depth ≈ 1) | 1.060 | 1.054 |
| Published setting: τ = 0.7, l_min = 2, replace | 1.183 | 1.096 |
| Same, union | 1.101 | 1.096 |
| Widest coverage: τ = 0.3, union (depth ≈ 5.7) | 1.371 | 1.209 |

- **No setting beats demand loading.** The best one predicts only one layer
  ahead; looking further raises the hit rate (up to 0.64, vs Ridge's 0.44)
  but each extra prefetch is less likely to be used. Even at depth 1, 78% of
  prefetches are used, below the 0.88 needed to pay for themselves; Ridge
  uses 88–89%.
- **Union re-anchoring helps when slots are scarce** (64 slots: 1.183 →
  1.101) and does not matter at 256.
- **The ranking depends on the prefetch cost.** Recomputing from the same
  counts with cheaper prefetches (as if transfers partly overlapped
  compute):

  | Prefetch cost (× measured) | 1.0 | 0.5 | 0.25 | 0 |
  |---|---:|---:|---:|---:|
  | Ridge, 64 slots | 0.983 | 0.774 | 0.670 | 0.565 |
  | Best SPICE-style, 64 slots | 1.060 | 0.796 | **0.606** | **0.365** |

  Below about a third of the measured cost, broad target-side coverage
  wins. This count-based model ignores **lead time**, though: a one-layer
  lookahead leaves one layer's compute to hide about 16 copies of about
  0.7 ms each, while whole-pass prediction can start copies a pass earlier.
  Settling this needs a timing-aware replay (transfer queue plus per-layer
  compute times), not a lower coefficient.

## Findings

1. **Draft-side prediction is more accurate than routing-only target-side
   prediction**, even though it is made earlier: about 0.44 vs 0.38–0.41 Recall@8.
2. **Prediction pays off only once the cache has room.** At 8 slots every
   policy, including the Oracle, is slower than demand loading, because
   prefetched experts are evicted before use (Ridge uses 55% of its prefetches
   at 8 slots, 89% at 64). At 64 slots only our heads (−1.7%) and the Oracle
   (−7.3%) win; Ridge is just above break-even.
3. **The SPICE-style policy loses despite a higher hit rate at 256 slots**
   (0.505 vs Ridge's 0.435). It issues about 1.7× as many prefetches and uses
   75% of them, against 88% for Ridge. Its confidence almost never reaches τ =
   0.7, so it nearly always stops at the minimum depth of 2. Each layer is
   then predicted twice (from two layers back, then from one), and prefetches
   from the first guess are wasted when the second one disagrees.
4. **Recency is a real baseline.** Reusing the previous pass's experts beats
   demand loading at 256 slots (0.980×); our heads beat it by about 7 points.
   The midterm lacked this comparison.
5. **Expert IDs do not carry across layers in Qwen3**: anchor-repeat is close
   to random.
6. **The ceiling is small even with perfect prediction** (−7% at 64 slots),
   because a prefetch costs almost as much as the miss it avoids and transfers
   do not overlap with compute (midterm CUPTI evidence). Copy/compute overlap
   matters as much as predictor quality.

## Limitations

- **Latency is modeled from counts.** It does not include copy/compute overlap,
  queueing on the single transfer stream, or predictor compute time; a live
  target-side predictor would also cost GPU time at every layer.
- **The cache starts empty** at each request and after each gap in the
  recorded passes; prefill passes are not replayed.
- **The SPICE-style predictor is a lower bound for SPICE.** It sees only the
  routed expert IDs, not hidden states, frozen routers or LoRE surrogates.
- **Tuning on validation, both sides.** The SPICE-style settings were swept
  on validation, as were our heads' Ridge α and MLP epoch in the scaling
  study, so all validation numbers are slightly optimistic. The test split
  settles this.
- **Prefetch cost is fixed, not timed.** Conclusions about overlap need the
  timing-aware replay above.
- **Validation only.** The test split stays unused until choices are frozen.

## Next steps

1. **Timing-aware replay (CPU).** Model the single FIFO copy stream (about
   0.7 ms per expert) and per-layer compute time, so lead time decides
   whether a prefetch arrives in time. This is what decides draft-side vs
   target-side once transfers overlap compute.
2. **Phase 1 (GPU, needs approval).** Record each layer's router input for
   about 20K passes (about 11 GiB in FP16), keeping the existing splits.
   The dataset has no token IDs, but collection decoded greedily
   (temperature 0), so outputs can be regenerated and run through the
   target in one forward pass. Recomputed routing must match the recorded
   `routing` before a row is used.
3. **Phase 2.** Train the hidden-state SPICE predictor (frozen routers, rank-16
   LoRE surrogates, routing-history context) and rerun this comparison,
   charging surrogate memory against the slot budget.
4. **Run the test split once** after the configurations are frozen.

## Reproduce

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_spice_baselines.py' -v
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m baselines.spice.evaluate \
    --output experiments/spice_phase0_validation_v2 --capacities 8,64,256
```

This took 68 minutes with 6 workers on an Apple-silicon laptop. Pass
`--dataset` if the merged dataset is not at its default path under
`experiments/`. The v1 run recorded base commit 600cea3, before `baselines/`
was committed.
