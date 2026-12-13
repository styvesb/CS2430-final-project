# Draft-informed eviction: overnight study (2026-12-11/12)

Status: replay (CPU) results only. No live GPU validation. Not committed.
The final report in `reports/final/` was not modified.

## 1. Goal

Close the gap between the deployed policy ("ours": residual head + isotonic calibration + admission + ENU eviction) and the Belady oracle, using the EAGLE-3 draft information. Earlier analysis showed most of the remaining gap is eviction, not prefetching (about 84% at 983 slots, 45% at 246 slots).

## 2. Method and evaluation protocol

- Replay uses the real `ResidencyScheduler` on recorded routing. Time is the fitted midterm cost model, so every number is **modeled time, not latency**. Replay overstates live gains (earlier: live is about 55-60% of the replay gain at 1-8% cache, and 10-25% above that).
- Capacities: 61, 123, 246, 492, 614, 983, 1984 slots (1-32% of 6,144 experts).
- Train: 1,463 requests. Validation: 75 requests (5,409 passes), used for all selection. Test: used **once** with frozen settings (plus a 2-request crash check whose numbers were not used).
- Draft scores for training passes are out-of-fold over 4 topic-family folds. Folds are very imbalanced (about 1.7k / 62k / 37k / 1.7k passes), which is a limitation.
- Intervals: paired request bootstrap, 10,000 resamples, seed 2430.
- "Gap closed" = (ours - new) / (ours - Belady hidden-prefetch bound). The Belady demand-only bound is a less strict reference.
- Metric below: modeled time relative to deployed "ours" (lower is better).

## 3. What was tested and why

### 3.1 Formula policies that put draft signals into ENU (hand-built)
ENU evicts the resident expert with the largest `d + L(1/r - 1)`, using a decayed use rate r. I generalised it to `T = L(1-p)(1+(1-q)/r)` for layers not yet run this pass, with p = P(used this pass) and q = P(used next pass). Why: the draft knows more than the use-rate history.
- `p_cur`, `p_stack`: p from the calibrated current-pass head (stacked with history).
- `q_next`: q from a new next-pass ridge head (recall@16 0.5035 vs 0.497 for rate only; logloss 0.240 vs 0.263 for history only).
- Hard protection of draft-expected experts, a windowed p, and mixing with plain ENU.

### 3.2 Learned idle-time scorer (main idea)
Predict N, the number of passes until an expert is next used (capped at 16; labels exact from recorded routing and cache-independent). Score = `d + L * E[min(N, H)]`. Separate models for layers not yet run this pass (AHEAD) and layers already run (RAN). Why: the formula needs hand-picked forms, and a learned scorer can combine the history and draft features directly.
- HistGradientBoosting Poisson models (v1 and v2 features).
- Numpy softmax distribution MLP with horizon truncation H=4 (`lrnh(4)`): **final candidate**.
- Features: layer, use rates at 3 decays, age, uses in last 4 passes, prior frequency, position, plus draft scores (current and next head). v2 added gap/overdue/total-rate/topic-state features.
- Learned admission (`lrnadm`), an end-to-end two-tower draft-conditioned scorer, and a no-draft control.

## 4. Results (full validation, 75 requests; ratio to ours)

| Policy | 61 | 123 | 246 | 492 | 614 | 983 | 1984 |
|---|---|---|---|---|---|---|---|
| ENU only | 1.024 | 1.024 | 1.022 | 1.020 | 1.019 | 1.017 | 1.013 |
| ours + p_stack + q_next (formula) | .999 | .994 | .980 | .951 | .941 | .933 | .959 |
| **ours + lrnh(4) (learned)** | **.998** | **.989** | **.966** | **.918** | **.899** | **.868** | **.886** |
| ours + lrn (HGB) | .998 | .989 | .967 | .922 | .905 | .879 | .883 |
| oracle p,q in ENU formula (diagnostic) | 1.010 | .987 | .917 | .764 | .753 | .787 | .906 |

### Frozen test split (evaluated once)
| Policy | 61 | 123 | 246 | 492 | 614 | 983 | 1984 |
|---|---|---|---|---|---|---|---|
| learned vs ours | .998 | .989 | .963 | .912 | .892 | .859 | .871 |
| formula vs ours | .998 | .994 | .977 | .946 | .937 | .928 | .955 |

Test CIs are narrow (for example 0.892 [0.886, 0.898] at 614) and test matches validation, so the validation selection did not overfit.

**Gap to the Belady hidden-prefetch bound closed (test):** learned 2.4 / 9.0 / 19.3 / 26.0 / 28.3 / 31.2 / 28.0% across the seven capacities; formula 1.4 / 5.1 / 12.0 / 15.8 / 16.5 / 16.0 / 9.8%. Against the demand-only Belady bound, the learned scorer reaches about 33-40% at 246 slots and above. At 61 slots ours already beats Belady demand-only.

Absolute (test, ratio to demand+LRU): ours .936/.878/.781/.632/.573/.864/.850 becomes about .934/.868/.752/.576/.511/.742/.740 with the learned scorer.

### Does the draft matter? No-draft control (validation only)
Same distribution MLP, trained with draft features removed:

| Slots | ours + lrnh(4), no draft | with draft | Draft share of gain |
|---|---|---|---|
| 246 | .993 | .966 | about 79% |
| 614 | .973 | .899 | about 73% |
| 983 | .958 | .868 | about 68% |

Hold-out deviance (fold 2): with draft 3.33 (ahead) / 3.77 (ran); without draft 4.23 / 4.17; ENU's implicit guess 9.46. So most of the improvement comes from the draft signal, and the learned history-only scorer adds only 0.7-4 points. The no-draft control was **not run on the test split** (validation only).

## 5. Negative or neutral results
- Hard protection of draft-expected experts: identical to the soft p version.
- `qmix`: negligible effect.
- Windowed p (4 layers): worse than all layers.
- Blending learned score with ENU: worse.
- v2 features and the topic head: no gain over v1 (589.3 vs 589.2 loads/pass at 246 slots).
- Two-tower end-to-end scorer: worse than the feature model (overfits across topic families; deviance 4.20/4.68).
- Learned admission: about 0.1% fewer loads but about 0.5% worse modeled time.
- HGB vs distribution MLP: similar deviance. The MLP lets us truncate the horizon (H=4 gives 0.4-1.2% fewer loads).
- Oracle diagnostics: perfect q alone would give .826 at 614; perfect p and q give .753. So there is room beyond the learned scorer, mostly in q.

## 6. Limitations
- Replay and modeled time only. Live gains are expected to be much smaller.
- **Host cost:** the learned scorer costs about +20 ms/pass over ours in the Python replay (74.6 vs 54.3 ms/pass, quiet single process, 6 requests, 614 slots; this includes cache simulation). A live pass is about 0.3-0.55 s, so about 4-7% overhead, which could erase the gain at small caches. Needs a GPU or C++ port.
- Live integration (mixin, GPU readout of the ensemble head, observer hook) was analysed but not implemented.
- Imbalanced topic folds; test used once; no-draft control not run on test.
- The Belady bound is computed on recorded routing; the cost model is extrapolated for capacities other than 64.

## 7. Reproducibility
- Code (uncommitted): `baselines/policy/{draft_evict,draft_evict_study,draft_evict_analyze,draft_evict_figures,learned_evict,learned_train,learned_mlp,next_pass,twotower}.py`, a minimal opt-in change to `baselines/spice/simulate.py`.
- Tests: `tests/test_draft_evict.py`, `tests/test_learned_evict.py` (with `test_adaptive*`, `test_spice_capacity_replay`: 23 tests OK).
- Outputs (gitignored): `experiments/draft_evict_v1/` (`validation_full`, `validation_lrn_v1dist`, `validation_nodraft`, `test_final`, `belady_test/`, trained models in `learned_v1_dist*`).
- Figures: `docs/results/figures/draft_evict_v1/` (time vs cache, gap closed; validation and test).
- Analysis: `python -m baselines.policy.draft_evict_analyze <run dirs> --refs ours`.
- Fixed during the study: a leak where the test split's stacked-p weights were fit on test rows (now fit on validation passes before the single test run).

## 8. What this adds, and next steps
1. A learned, draft-conditioned time-to-next-use eviction scorer, which closes 19-31% of the gap to the Belady hidden-prefetch bound at 246+ slots (test), about twice what the formula version achieves.
2. A control showing the draft supplies about 70-80% of that gain.
3. A decomposition of the gap (eviction vs prefetch) and several negative results.

Next: port the scorer to GPU or C++ to remove the host cost, then validate live (one L40S run, needs approval); tune horizon per capacity; consider a better q head, since oracle q is worth 7-17 more points.
