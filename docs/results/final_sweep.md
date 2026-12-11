# Final live sweep: latency vs GPU expert cache size (Dec 11, 2026)

Question: how much of the cost of streaming MoE experts over PCIe can residency scheduling remove, as a function of the GPU
expert-cache size, and how far is our system from an oracle with exact future knowledge?

All numbers below are **live, measured** on one L40S, batch 1, greedy, `ignore_eos`, cold cache before every request, Qwen3-30B-A3B
with the EAGLE-3 draft (gamma 2). Replay numbers (CPU, modeled time) are labelled as such. Raw data and scripts are listed at the end.

## Modes compared

| Name | What it is |
|---|---|
| Default | LRU eviction, demand loading only |
| ENU only | Expected-next-use eviction, demand loading only (**no draft information**) |
| Midterm K=8 | Draft Ridge head prefetches the top 8 experts per layer, LRU eviction (the midterm system) |
| **Ours** | Whole-pass residual-MLP head + calibrated cost-aware admission + ENU eviction + 1-layer prefetch window |
| Oracle + Belady | Recorded exact routing: prefetch exactly the experts that will be used, evict by farthest next use (Belady). The Belady lookup and all planning/dispatch cost are **included** in its latency (host cost 0.5 to 2.4 s per request). |
| SPICE | **Not in these plots.** See "Limitations". |

## Protocol

* Capacities: 61, 123, 246, 492, 983, 1,984, 2,976 slots = 1%, 2%, 4%, 8%, 16%, 32%, 48% of the 6,144 experts (9 MiB/slot).
  The fused MoE kernel accepts at most 1,023 experts per call, so 1,984 and 2,976 slots run as **paged pools** (2x992 and 3x992 slots, each layer range owns one page). A page is a restriction compared with a flat pool.
* Main sweep: 10 benchmark prompts x 3 repetitions x 24 tokens per mode, modes interleaved per prompt in one session per capacity, plus 5 timeline-profiled prompts per mode.
* Ablation modes at 2%, 8% and 32% (same sessions, so paired).
* Held-out generalization: 30 prompts from the **test split** of `prompts/workload_v2.jsonl` (24 tokens, 1 rep) and 5 of them at 96 tokens (2 reps), at 4% and 16%. The predictor, calibrator and policy settings were frozen before these runs.
* Statistics: per prompt the repetitions are averaged; the ratio is sum(mode latency)/sum(default latency) over prompts; 95% CI by bootstrap over prompts (10,000 resamples, seed 2430). Pairing is within the same session and prompt.
* Quiet host: the CPU replay jobs were paused (SIGSTOP) while the live sessions ran; an earlier smoke run showed that concurrent CPU work inflates host-bound timings by up to 2x.
* **Correctness checks:** every mode in every session produced token-for-token identical output to the default (67 session/mode rows, 0 mismatches). Every oracle+Belady row is "pure" (whole request replayed with the future known, 0 misaligned, 0 fallbacks).

## Results

![latency vs capacity](figures/sweep_v1/fig1_latency_vs_capacity.png)


#### Live, benchmark prompts, 24 tokens (n=10 prompts x 3 reps): ratio to default, 95% CI

| Cache | Slots | Default (s) | ENU only | Midterm K=8 | **Ours** | Oracle+Belady |
|---|---:|---:|---:|---:|---:|---:|
| 1.0% | 61 | 10.91 | 0.986 [0.985, 0.988] | 1.018 [1.003, 1.032] | 0.961 [0.957, 0.966] | 0.916 [0.913, 0.919] |
| 2.0% | 123 | 10.81 | 0.951 [0.948, 0.955] | 1.002 [0.986, 1.019] | 0.929 [0.923, 0.935] | 0.880 [0.877, 0.883] |
| 4.0% | 246 | 10.86 | 0.890 [0.881, 0.900] | 0.973 [0.955, 0.990] | 0.872 [0.862, 0.884] | 0.759 [0.752, 0.766] |
| 8.0% | 492 | 10.82 | 0.795 [0.782, 0.808] | 0.918 [0.897, 0.939] | 0.780 [0.767, 0.794] | 0.571 [0.556, 0.588] |
| 16.0% | 983 | 7.33 | 0.971 [0.948, 0.994] | 0.985 [0.970, 1.002] | 0.959 [0.934, 0.984] | 0.647 [0.636, 0.657] |
| 32.3% | 1984 | 5.38 | 0.984 [0.970, 0.998] | 1.007 [0.999, 1.016] | 0.982 [0.968, 0.997] | 0.766 [0.749, 0.782] |
| 48.4% | 2976 | 4.39 | 0.998 [0.995, 1.002] | 1.021 [1.016, 1.027] | 1.005 [1.000, 1.011] | 0.916 [0.892, 0.942] |

#### Held-out test-split prompts, 24 tokens (n=30)

| Cache | Slots | Default (s) | ENU only | Midterm K=8 | **Ours** | Oracle+Belady |
|---|---:|---:|---:|---:|---:|---:|
| 4.0% | 246 | 11.49 | 0.866 [0.856, 0.876] | 0.937 [0.932, 0.943] | 0.840 [0.832, 0.848] | 0.744 [0.736, 0.752] |
| 16.0% | 983 | 7.29 | 0.933 [0.917, 0.948] | 0.963 [0.958, 0.968] | 0.914 [0.901, 0.927] | 0.628 [0.614, 0.643] |

#### Held-out test-split prompts, 96 tokens (n=5 prompts x 2 reps)

| Cache | Slots | Default (s) | ENU only | Midterm K=8 | **Ours** | Oracle+Belady |
|---|---:|---:|---:|---:|---:|---:|
| 4.0% | 246 | 34.22 | 0.826 [0.798, 0.842] | 0.921 [0.904, 0.937] | 0.797 [0.773, 0.815] | 0.703 [0.693, 0.712] |
| 16.0% | 983 | 17.96 | 0.923 [0.896, 0.950] | 0.959 [0.946, 0.998] | 0.905 [0.879, 0.932] | 0.573 [0.544, 0.656] |

#### Does the draft add value over ENU alone? Ours / ENU-only, paired

| Set | Slots | Tokens | Ratio [95% CI] |
|---|---:|---:|---:|
| live | 61 | 24 | 0.975 [0.970, 0.979] |
| live | 123 | 24 | 0.976 [0.972, 0.980] |
| live | 246 | 24 | 0.980 [0.973, 0.987] |
| live | 492 | 24 | 0.981 [0.976, 0.986] |
| live | 983 | 24 | 0.987 [0.983, 0.992] |
| live | 1984 | 24 | 0.998 [0.994, 1.002] |
| live | 2976 | 24 | 1.007 [1.005, 1.010] |
| heldout | 246 | 24 | 0.969 [0.966, 0.973] |
| heldout | 246 | 96 | 0.964 [0.960, 0.970] |
| heldout | 983 | 24 | 0.980 [0.976, 0.985] |
| heldout | 983 | 96 | 0.980 [0.972, 0.993] |

### How much of the default-to-oracle gap is closed

Gap closed = (1 - ratio) / (1 - oracle ratio), live. The loads columns are the **CPU replay** (validation split, flat pool), not live.

| Cache | Slots | Gap closed by ENU only | Gap closed by ours | Replay Belady bound (loads/pass) | Replay ENU (loads/pass) | Replay ours (loads/pass) | Replay demand (loads/pass) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1.0% | 61 | 16% | 46% | 740 | 751 | 752 | 784 |
| 2.0% | 123 | 41% | 59% | 678 | 703 | 704 | 784 |
| 4.0% | 246 | 46% | 53% | 557 | 621 | 622 | 784 |
| 8.0% | 492 | 48% | 51% | 366 | 498 | 498 | 784 |
| 16.0% | 983 | 8% | 12% | 198 | 323 | 323 | 378 |
| 32.3% | 1984 | 7% | 8% | 78 | 128 | 129 | 153 |
| 48.4% | 2976 | 2% | -7% | 54 | 65 | 65 | 67 |

### Ablation (live, residual head unless stated)

![ablation](figures/sweep_v1/fig2_ablation.png)

### Where the time goes (timeline profiler)

![time breakdown](figures/sweep_v1/fig3_time_breakdown.png)

Replay and live agree on the ordering of the policies but the replay overstates every gain (modeled time counts only transfers):

![replay vs live](figures/sweep_v1/fig4_replay_vs_live.png)

## Findings

1. **The gain is real, peaks at 8% of experts, and disappears at large caches.** Ours is 0.961, 0.929, 0.872, 0.780 of the default latency at 1%, 2%, 4%, 8% (all CIs exclude 1), then 0.959, 0.982, 1.005 at 16%, 32%, 48%. The 48% point is a tie.
2. **ENU eviction is most of the win.** ENU needs no draft at all and gives 0.795 at 8%. Ours adds 1.3 to 2.5 points on top (paired ours/ENU 0.975 to 0.987 with CIs below 1 from 1% to 16%, and 0.964 to 0.980 on held-out prompts); at 32% the extra is zero and at 48% it is 0.7% **worse** (1.007 [1.005, 1.010]).
3. **LRU has a cliff.** The model scans layers cyclically, which is consistent with LRU getting almost no reuse until the cache holds about one pass worth of experts (the replay shows LRU loading the same 784 experts per pass from 61 to 492 slots, 378 at 983): the default latency is flat at 10.8 s from 1% to 8%, then falls to 7.3 s at 16%. ENU degrades smoothly, so the ENU gain is largest just below the cliff and smaller above it. The curve in Fig 1 should be explained this way, not as the method weakening.
4. **Component ablation** (Fig 2): at 2% and 8%, draft prefetch alone with LRU (0.987 / 0.900) is clearly worse than ENU alone (0.951 / 0.795); calibrated admission helps LRU (0.956 / 0.884); adding ENU gives 0.946 / 0.792; adding the 1-layer window gives 0.929 / 0.780. At 32% all steps are within about 1% and the CIs overlap. The residual head beats the Ridge head by 0.7 to 0.9 points at 2% and 8% (0.929 vs 0.937, 0.780 vs 0.787), a small difference whose unpaired CIs overlap at both capacities (no paired Ridge-vs-residual test was run here; the earlier 768-slot paired test favoured the residual head by about 1 point).
5. **Generalization.** On 30 held-out test-split prompts at 4% ours is 0.840 [0.832, 0.848] (benchmark prompts: 0.872), at 16% 0.914 [0.901, 0.927] (benchmark: 0.959). At 96 tokens (5 prompts, 10 requests) ours is 0.797 at 4% and 0.905 at 16%, so the gain does not fade with longer generation. The 96-token cells are small samples.
6. **The oracle is far away, and its real cost is high.** Even with the Belady lookup and all planning cost included the oracle reaches 0.571 at 8% and 0.647 at 16%; ours closes about half of the gap at 1% to 8% and only 12% at 16%. At small caches the oracle does **not** load less (12,659 vs 12,701 loads per request at 1%); its gain comes from turning demand loads into prefetches that overlap compute. Its host planning cost is 0.5 to 2.4 s per request (Fig 3), 25 to 30% of its latency at small caches.
7. **Transfer hiding works but is limited** (Fig 3 and `transfer_overlap_check.md`): 68% to 93% of our good-prefetch copy time and 54% to 100% of the oracle's is hidden behind compute; an earlier bottleneck study found the link about 90% busy at 768 slots, so hiding can recover at most about the per-pass compute.
8. **Replay overstates live gains** (Fig 4): live gains are about 55% to 60% of the replay's modeled gains at 1% to 8% and only 10% to 25% at 16% and above (for ENU and for ours), with the same ordering. Use replay for relative comparisons and live for absolute claims.

## Limitations (state these in the report)

* **SPICE is missing.** The trained SPICE draft checkpoint and its saved predictions are no longer on this instance (`experiments/spice_draft_v1/` and the prediction file are gone), so SPICE could not be replayed at the new capacities. The only SPICE numbers are the earlier report (`spice_3_comparison.md`: modeled time at 8, 64 and 256 slots, old cost model). Retraining needs about 24 minutes of GPU training plus hidden-state collection and prediction, and has not been run.
* 1,984 and 2,976 slots are paged pools (restricted placement), the replay is flat, and vLLM falls back to a default (untuned) MoE kernel config for 992-expert pages; both affect all modes equally at a given capacity but add an offset versus the smaller capacities. Do not compare absolute latencies across the 983/1,984 boundary.
* Ten benchmark prompts at 24 tokens (30 requests per mode); the 96-token held-out cell has 10 requests per mode.
* The 983-slot Belady/oracle row has an unusually large gap to every non-oracle policy; the replay bound shows the same (198 loads per pass versus 323), so we believe it is real.
* The residual head was trained and calibrated on training/validation data only and was never fitted on the test split; the benchmark prompts are not in the test split, but they are not formally a held-out set either (hence the separate held-out runs).
* The oracle uses exact recorded routing for the same prompt and decoding path; it is an upper bound for any predictor, not a deployable system.

## Files

* Raw live data: `experiments/sweep_live_v1/slots*/`, `experiments/sweep_heldout_v1/slots*/` (`measured.jsonl`, `timeline/`, `config.json`), run script `experiments/sweep_main_run.sh`, policy file `experiments/policy_artifacts_sweep_v1.json`.
* Analysis: `benchmarks/sweep_analysis.py`, `benchmarks/sweep_figures.py`; outputs `experiments/sweep_analysis_v1/` (summary.csv/json, timeline/, tables.md, gap.md, figures/). Figures copied to `docs/results/figures/sweep_v1/`.
* CPU: `experiments/sweep_replay_validation_v1/` (replay, residual head, validation split, flat pool), `experiments/sweep_belady_bound_v1/` (Belady load bounds).
* Aborted/superseded first attempts kept in `experiments/sweep_aborted_wrong_caps/` (flat 3,072-slot pool crashed in the fused MoE kernel: more than 1,023 experts).
