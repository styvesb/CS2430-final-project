# Recency-weighted history, draft+history blend, budget and threshold (validation split)

Date: 2026-12-10. CPU only. Code `baselines/history/` (tests: `tests/test_history_baseline.py`, 3 pass;
`tests.test_spice_baselines` 20 pass after adding the optional `prefetch_min_score` argument to `simulate`).
Outputs: `experiments/history_offline_validation_v1/`, `experiments/history_replay_validation_v1/`.
5,409 validation passes, 75 requests. Time is the fitted midterm cost model (not measured); 256 slots use
coefficients extrapolated from the 64-slot fit. Same scheduler, lookahead 4 and rows as `spice_3_comparison.md`.

## Offline
| Predictor | R@8 | R@16 | Occ@8 |
|---|---:|---:|---:|
| History only, previous pass (beta 0) | 0.279 | 0.497 | 0.324 |
| History only, best (beta 0.7) | 0.316 | 0.514 | 0.398 |
| Ridge (draft) | 0.4346 | 0.702 | 0.525 |
| Ridge + history (beta 0.7, w 0.25; best of 36 on validation R@8) | 0.4382 | 0.710 | 0.536 |

History adds +0.004 R@8 to the draft head. The draft state already carries the recent context.
Over-weighting history hurts (w >= 1 falls to 0.35-0.41).

Precision at budget (top-K per layer, share of prefetched experts the pass needs):
| K | 2 | 4 | 6 | 8 | 12 | 16 |
|---|---:|---:|---:|---:|---:|---:|
| Ridge | 0.973 | 0.951 | 0.922 | 0.887 | 0.804 | 0.716 |
| Ridge + history | 0.977 | 0.955 | 0.928 | 0.894 | 0.813 | 0.725 |
Break-even is 0.88 misses avoided per prefetch, so fixed K=8 sits right at it.

## Replay: modeled time relative to demand (below 1 beats demand)
| Policy | 64 slots | 256 slots* |
|---|---:|---:|
| Oracle (reference) | 0.927 | 0.853 |
| Ridge, K=8 (midterm setting) | 0.983 | 0.912 |
| Ridge, K=4 | 0.972 | 0.937 |
| Ridge, K=6 | 0.970 | 0.919 |
| Ridge, K=8, score >= 0.7 | 0.962 | 0.911 |
| Ridge + history, K=8 | 0.978 | 0.897 |
| Ridge + history, K=8, score >= 0.7 | 0.968 | 0.893 |
| **Ridge + history, K=8, score >= 0.8** | **0.961** | **0.897** |
| Ridge + history, K=8, score >= 0.9 | 0.961 | 0.911 |
Full table (15 policies x 2 capacities) in `residency.csv`.

## Reading
- Cost-aware admission works as the midterm predicted: fewer, more certain prefetches raise misses avoided per
  prefetch (0.92 -> 1.0-1.05 at 64 slots) and recover 1.5-2.2 points of the gap to demand at 64 slots, 1.5-2 at 256.
- At 256 slots a smaller budget alone (K=2..6) is worse than K=8: the retained experts matter there, so only
  low-confidence prefetches should be dropped (threshold), not a blanket cut.
- The history blend helps replay more (up to 1.5 points) than its +0.004 Recall suggests, but gains of
  <= 0.5 point between neighbouring configurations are within selection noise: 15 configurations were compared on
  the same 75 validation requests. No confidence intervals yet.
- The best configuration is 3.9% (64 slots) / 10.3% (256 slots) below demand in modeled time; the Oracle is 7.3% / 14.7%.
- Not yet a live result: modeled time, no copy/compute overlap, no predictor compute.

## Frozen for the one test run (chosen on validation as the lowest mean time over 64 and 256 slots)
Ridge + history, beta 0.7, w 0.25, K=8, min score 0.8.
