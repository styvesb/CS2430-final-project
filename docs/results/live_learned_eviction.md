# Live test of learned eviction vs the final-report policy (2026-12-12)

Question: how much faster is last night's learned time-to-next-use eviction than the policy in the final report ("Ours": residual head + calibrated admission + ENU eviction), measured live?

## Setup
- One L40S, batch 1, greedy, cold cache per request, Qwen3-30B-A3B + EAGLE-3 (gamma 2). Flat pools of 246, 614 and 983 slots (4%, 10%, 16%).
- Modes, interleaved per prompt in one session per capacity (paired): `demand@lru` (default), `new_resid@resid_cal_enu_la1` (final-report "Ours"), `new_resid@resid_cal_enu_la1+lrn` (Ours with the eviction victim chosen by the learned scorer, horizon 4).
- Prompts: held-out TEST split of `prompts/workload_v2.jsonl`: 30 prompts x 2 repeats at 24 tokens, 5 prompts x 2 repeats at 96 tokens. Scorer, calibrator and settings were frozen before (trained on training requests only; selected on validation replay).
- Statistics: per prompt mean over repeats; ratio of summed latency; 95% CI by bootstrap over prompts (10,000 resamples, seed 2430). Quiet host (no other jobs).
- Correctness: for every prompt/repeat, the 3 modes produced identical token IDs (0 mismatching groups of 70 in each session).
- Code: `baselines/policy/learned_live.py` (class-swap mixin, GPU ensemble ridge heads, timing counters), opt-in `+lrn` suffix in `benchmarks/capacity_experiment.py`, run script `experiments/live_learned_run.sh`, analysis `baselines/policy/analyze_live_learned.py`. Data: `experiments/live_learned_v1/`.
- Startup check: GPU ridge heads vs CPU reference max abs difference 3.6e-7.

## Results: live latency ratio of the learned eviction to the final-report policy (lower is better)

| Slots | 24 tokens (30 prompts) | 96 tokens (5 prompts) | Replay prediction | Loads/request: Ours -> learned | Scorer host time per request |
|---|---|---|---|---|---|
| 246 | 1.012 [1.006, 1.017] | 1.022 [1.014, 1.036] | 0.963 | 12,028 -> 11,695 (-2.8%) | about 1.19 s |
| 614 | 0.993 [0.982, 1.004] | 0.999 [0.982, 1.028] | 0.892 | 9,376 -> 8,790 (-6.3%) | about 0.95 s |
| 983 | 0.995 [0.984, 1.007] | 1.001 [0.978, 1.042] | 0.859 (test replay) | 7,623 -> 7,088 (-7.0%) | about 0.78 s |

Against the default (LRU, demand), 24 tokens: Ours 0.840 / 0.686 / 0.912 and learned 0.850 / 0.681 / 0.908 at 246 / 614 / 983 slots.

## Interpretation
- The learned scorer does what it was built to do live: 3-7% fewer expert loads than the final-report policy at the same cache size.
- It does not translate into latency: the gain is not significant at 614 and 983 slots, and 1-2% slower at 246 slots. The final-report result is not improved.
- The cause is host cost. The scorer (numpy MLP over all 6,144 keys at each pass start, per-layer updates, plus the per-eviction argmax) takes 0.8-1.2 s of host time per request (about 50-70 ms per pass), about 10-12% of a request, which cancels the load saving. The GPU readout of the two ridge heads is negligible (about 7 ms per request).
- Live gains were also expected to be smaller than replay (replay uses a modeled time); here the load reduction is real but its time value is partly hidden because a request is bound by host work and transfers that overlap.
- Caveats: the scorer's host time includes the base ENU victim search it wraps, so it overstates the pure scorer overhead; 96-token results use only 5 prompts; the sessions used 3 capacities only.

## Next step suggested (not run)
Cut the scorer's host time (vectorize/batch the per-layer updates, evaluate the AHEAD model only for keys that can be victims, port to GPU or C++) and re-run one capacity (614) to see how much of the roughly 6% load reduction becomes latency.

## Re-run at 614 slots with the cheaper scorer (same day, `experiments/live_learned_v2/slots614`)
Changes (no change to decisions; loads per request are identical, 8,790, and token IDs match across modes in all 70 groups):
- Victim search: one ranked candidate list of the residents per layer step (top 32 plus ties; exact fallback to a full ranking), instead of an argmax over all 6,144 keys at every eviction. On real routing it chose the same victims as the original code (identical per-request loads in replay) and halved the victim time in replay.
- The pass-start scorer (AHEAD model, 6,144 rows) runs on the GPU on its own CUDA stream (0.3 ms instead of about 6 ms; max abs difference to the CPU scorer 7e-6).
- Per-layer history updates and the small per-layer scorer stayed on the CPU (many tiny operations; a GPU port would not help).

| | v1 (first run) | v2 (cheaper scorer) |
|---|---|---|
| Latency ratio to the final-report policy, 24 tokens (30 prompts) | 0.993 [0.982, 1.004] | **0.983 [0.972, 0.994]** |
| Same, 96 tokens (5 prompts) | 0.999 [0.982, 1.028] | 0.987 [0.969, 1.016] |
| Latency ratio to default (24 tokens) | 0.681 | 0.674 (final-report policy 0.685) |
| Scorer host time per request | about 950 ms | about 500 ms (pass start 12, per-layer updates 220, victim search 270*) |
| Expert loads per request (Ours -> learned) | 9,376 -> 8,790 | 9,376 -> 8,790 |

*The victim figure also counts plain ENU evictions in passes that have no scorer input (prefill), so it overstates the scorer.

Reading: at 614 slots the learned eviction is now a statistically significant 1.7% faster than the final-report policy (0.983, CI excludes 1), against 0.892 predicted by replay. The remaining scorer cost (about 0.5 s per request, about 6%) still absorbs most of the 6.3% load reduction. The 246 and 983 slot sessions were not re-run with the cheaper scorer.
Caveat: v1 and v2 are separate sessions (the final-report policy and default rows reproduce within 0.1%, 7.87 s and 11.48 s in both), and the 96-token result (5 prompts) is not significant.

## Cheapest scorer + live no-draft control, 614 slots (`experiments/live_learned_v3/slots614`)
Further cost cuts, decisions unchanged (identical loads vs the per-layer version on real routing at 246 and 614 slots, unit tests compare against the previous code):
- The per-layer model calls are gone: at pass start every key is scored once under both outcomes ("used / not used in this pass") in one GPU batch, and the per-layer step just picks the entry; the history update runs once per pass.
- Both scorers run on the GPU (own CUDA stream); the ranked-candidate victim search stays on the CPU.
- Host timing now counts only passes where the scorer is active.

New control mode `+lrnnd`: the same scorer trained **without any draft feature** (history only), run live in the same session on the same prompts.

| 614 slots, held-out test prompts | learned eviction with draft | learned eviction, no draft (control) |
|---|---|---|
| Ratio to final-report policy, 24 tokens (30 prompts x 2 reps) | **0.959 [0.949, 0.969]** | 0.999 [0.994, 1.004] |
| Same, 96 tokens (5 prompts x 2 reps) | **0.954 [0.938, 0.982]** | 0.994 [0.989, 1.007] |
| Ratio to default LRU (24 tokens) | 0.658 | 0.685 (final-report policy 0.686) |
| Expert loads per request | 8,790 | 9,327 (final-report policy 9,376) |
| Scorer host time per request (pass start / per-layer / victim search) | about 180 ms (20 / 41 / 115) | about 190 ms |

Reading: with the cheaper scorer the learned eviction is 4.1% faster than the final-report policy at 614 slots (replay predicted 10.8%). The same scorer without the draft features gives no live gain (0.999), so the speed-up comes from the draft information, not from learning an eviction rule from history alone. Tokens identical across all four modes in all 70 groups. Scorer host time fell from about 950 ms (first run) to about 180 ms per request.

## All three capacities, cheapest scorer, live, held-out test prompts (`experiments/live_learned_v3/`)
Four modes interleaved per prompt in one session per capacity: default LRU, final-report policy ("Ours"), Ours + learned eviction with draft (`+lrn`), Ours + the same scorer trained without any draft feature (`+lrnnd`). 24 tokens: 30 prompts x 2 repeats; 96 tokens: 5 prompts x 2 repeats. Ratios of summed latency, 95% CI by bootstrap over prompts (10,000, seed 2430). Tokens identical across the four modes in all 70 prompt/repeat groups of every session.

| Slots | `+lrn` / Ours, 24 tok | `+lrnnd` / Ours, 24 tok | `+lrn` / `+lrnnd`, 24 tok | `+lrn` / Ours, 96 tok | `+lrn` / `+lrnnd`, 96 tok | Loads/request: Ours -> `+lrn` (`+lrnnd`) | Scorer host time/request |
|---|---|---|---|---|---|---|---|
| 246 | 0.983 [0.978, 0.988] | 1.003 [1.001, 1.004] | 0.980 [0.976, 0.984] | 0.985 [0.977, 0.998] | 0.986 [0.980, 0.995] | 12,028 -> 11,695 (12,042) | about 195 ms |
| 614 | 0.959 [0.949, 0.969] | 0.999 [0.994, 1.004] | 0.960 [0.955, 0.966] | 0.954 [0.938, 0.982] | 0.959 [0.947, 0.974] | 9,376 -> 8,790 (9,327) | about 180 ms |
| 983 | 0.959 [0.948, 0.970] | 0.997 [0.990, 1.004] | 0.962 [0.956, 0.968] | 0.947 [0.926, 0.983] | 0.955 [0.943, 0.977] | 7,623 -> 7,088 (7,519) | about 160 ms |

Ratio to the default LRU (24 tokens): Ours 0.840 / 0.686 / 0.912 and `+lrn` 0.826 / 0.658 / 0.874 at 246 / 614 / 983 slots.

Summary: with the draft, learned eviction is 1.7% / 4.1% / 4.1% faster than the final-report policy at 246 / 614 / 983 slots; the identical scorer without the draft is within 0.3% of the final-report policy at every size (not faster), so the gain comes from the draft information. Replay predicted 3.7% / 10.8% / 14.1% (test split). Limitations: gains are a few percent, one session per size, 96-token rows use 5 prompts, the scorer still costs about 0.2 s of host time per request, the no-draft control was trained with the same recipe but is a single control, and the scorer was selected on replay.
