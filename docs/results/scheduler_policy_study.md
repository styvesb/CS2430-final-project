# Scheduler and eviction study: what worked, and by how much

Dates: 2026-12-10/11. Live runs on one L40S (48 GB), Qwen3-30B-A3B BF16 + EAGLE-3 (gamma 2), vLLM 0.32.0 fork,
the repo's ten benchmark prompts (outside every dataset split), 24 output tokens, greedy, batch 1, cold expert cache
before every request, async transfers, 2 measured repetitions per prompt, one warm-up per mode. **Every measured
request reproduced the reference token IDs and speculative work** (the runner asserts it).
Code is opt-in; the committed default behaviour is unchanged (see "Running it").

## Answer in one paragraph

Most of the available gain is in **eviction, not prefetching**. Replacing LRU with the already-implemented
expected-next-use rule (ENU, no predictor involved) cuts request latency by **1.7% / 11.5% / 19.8%** at 64 / 256 / 768
expert slots. The draft head's value is as a **calibrated, cost-aware admission filter** on top: it adds another
**1.3-1.7 points at 64 and 256 slots** (CIs exclude zero) and about 0.4 at 768 (borderline). The midterm
policy (draft head, K=8 prefetch, LRU) is 1.4% *slower* than demand at 64 slots and only 2.9% / 5.4% faster at 256 / 768.
Best configuration: calibrated admission + ENU + 1-layer window, **3.4% / 12.6% / 20.1% faster than the current default**,
faster on 10 of 10 prompts at every capacity (about 0.4 s / 1.4 s / 1.9 s saved per 24-token request).

## Live results (latency relative to the current default `demand@lru`, paired by prompt, 95% prompt-bootstrap CI)

| Policy | 64 slots | 256 slots | 768 slots |
|---|---|---|---|
| default demand (LRU, no prediction) | 1.000 (10,933 ms) | 1.000 (10,882 ms) | 1.000 (9,617 ms) |
| **midterm policy**: Ridge head, K=8, LRU | 1.014 [0.999, 1.028], 4/10 faster | 0.971 [0.953, 0.988], 9/10 | 0.946 [0.909, 0.980], 8/10 |
| demand + ENU eviction (no predictor) | 0.983 [0.981, 0.984], 10/10 | 0.885 [0.877, 0.893], 10/10 | 0.802 [0.777, 0.826], 10/10 |
| Ridge K=8 + ENU | 1.016 [1.003, 1.030], 3/10 | 0.907 [0.891, 0.924], 10/10 | - |
| calibrated admission, LRU (idea 1) | 0.973 [0.968, 0.978], 10/10 | 0.942 [0.933, 0.951], 10/10 | - |
| calibrated admission + ENU, window 4 | 0.984 [0.980, 0.988], 10/10 | 0.889 [0.881, 0.898], 10/10 | 0.810 [0.785, 0.835], 10/10 |
| calibrated admission + ENU, window 2 (idea 3) | 0.972 [0.968, 0.977], 10/10 | 0.880 [0.870, 0.889], 10/10 | - |
| **calibrated admission + ENU, window 1 (ideas 1-3)** | **0.966 [0.961, 0.970], 10/10** | **0.874 [0.865, 0.883], 10/10** | **0.799 [0.774, 0.824], 10/10** |
| + online precision controller (idea 4) | 0.986 [0.980, 0.993], 9/10 | 0.891 [0.882, 0.901], 10/10 | - |

Does the draft add anything beyond ENU? Best configuration vs `demand@enu` (same session, paired):
**0.983 [0.978, 0.987] at 64, 0.987 [0.983, 0.992] at 256, 0.996 [0.992, 1.000] at 768.** So yes at small and medium
capacity (1.3-1.7%), negligibly at 768.

Loads per request (mean): 64 slots demand 13,640 vs best 13,288; 256 slots 13,589 vs 11,748; 768 slots 11,878 vs 9,067.
Prefetches per request for the best mode: 1,176 / 907 / 528, against 4,550 / 3,872 / 2,056 for K=8.

## Per-idea verdict

1. **Calibrated cost-aware admission: worked, modestly.** Rule: prefetch only if
   p(expert needed) - w * p(victim reused) > C_prefetch/C_miss (0.887) + margin, with p from an isotonic calibration of the
   Ridge scores (held-out ECE 0.0004) and p(victim) from a reuse-by-age table fitted on training traces.
   With LRU it turns the midterm policy's +1.4% into -2.7% at 64 slots and -2.9% into -5.8% at 256, with 3-4x fewer
   prefetches. It never prefetches when that cannot pay, so it also removes the +15% harm at 8 slots seen in replay
   (modelled 1.000 vs 1.153). The victim term needs a small weight: w = 0.1 works, w >= 0.25 stops prefetching almost
   entirely (replay), because most residents of a full pool are evicted before they could be reused, so their raw
   reuse probability overstates the loss.
2. **ENU eviction: the large win.** Already implemented (`VPR_EVICTION_RULE=enu`), never in the midterm comparison.
   It uses recency/frequency use rates and layer distance and no draft information, so **this gain says nothing about
   draft models**; it is a better cache policy under every predictor. Replay: decay 0.8/0.9/0.95 are within 0.4 points.
   Fixed K=8 prefetch on top of ENU is worse than ENU alone (1.034x and 1.025x of ENU at 64 / 256 slots): ENU already
   keeps what is reused, and extra speculative loads displace it.
3. **Capacity-aware window: a shorter window is better here, contrary to the 4-layer default.** Window 1 beat 2, 4 at
   every live capacity (64: 0.966 / 0.972 / 0.984; 256: 0.874 / 0.880 / 0.889). Replay agrees at 64 slots (0.935 at
   window 1, 0.973 at window 8) and is flat at 256. Caveat: a 1-layer window gives prefetch almost no lead time, so
   the benefit is cheaper loads and less eviction pressure, not hidden latency; a rule tied to S was not derived
   (window 1 was best at all three capacities), so the setting is simply "1".
4. **Online precision controller: did not help.** Live 0.986 / 0.891 vs fixed 0.984 / 0.889 (window 4); replay
   0.947-0.952 vs 0.946. The calibrated threshold is already near the optimum, so there is nothing to adapt.

## What went wrong along the way (kept for honesty)

* First live attempt used the wrong Python environment (`.venv`, unpatched vLLM) and ran out of GPU memory;
  the patched fork lives in `.venv-residency`. Log kept as `experiments/policy_live_smoke_v1_failed_wrong_env.log`.
* A first live session at 64 slots was aborted at 96/180 requests: calibrated admission + ENU was **6% slower** than ENU alone
  although its load counts were lower. Cause: my planning loop searched for an ENU victim (a 6,144-element scan) for
  every non-resident candidate before testing its probability; ~17,000 searches per request. Skipping candidates whose
  probability is already below the threshold (it cannot pass whatever the victim) changes no decision and removed the
  cost. The partial data is kept in `experiments/policy_live_v1_aborted_slow_planning/`; all reported numbers are
  from the rerun with the fix. Planning host cost is therefore real and worth watching at larger S.
* The replay overstates gains at small capacity because modelled time is linear in loads with no fixed per-pass cost:
  ENU is 0.955 / 0.785 in replay vs 0.983 / 0.885 live at 64 / 256 slots.

## Replay (CPU, modelled time = fitted midterm cost model; 256 slots extrapolated), 75 requests

Time relative to LRU demand, validation (calibration cross-fitted by request) / **test** (calibrator fitted on all validation passes, run once, policies frozen beforehand):

| Policy | 64 slots | 256 slots |
|---|---|---|
| demand + ENU | 0.955 / **0.956** | 0.785 / **0.791** |
| Ridge K=8 (midterm) | 0.983 / **0.983** | 0.912 / **0.912** |
| Ridge K=8 + ENU | 0.979 / **0.979** | 0.800 / **0.805** |
| calibrated admission, LRU | 0.959 / **0.960** | 0.893 / **0.894** |
| calibrated admission + ENU | 0.946 / **0.947** | 0.775 / **0.780** |
| calibrated admission + ENU, window 1 | 0.935 / **0.936** | 0.770 / **0.776** |

Intervals (request bootstrap) are about +/-0.005 and every request is faster than demand under the ENU rows.
Sweeps behind the choices: `experiments/policy_replay_{core,core2,ideas34}_v1`; the 8-slot result (K=8 is +15%,
the calibrated rule 1.000) is in `policy_replay_core_v1`.

## Caveats

* Ten prompts, 24 tokens, batch 1, cold cache before each request, 2 repetitions: intervals describe this workload.
  Modes within a capacity ran in one session (paired, rotated order); capacities ran in separate sessions.
* The calibrator and reuse table come from the existing dataset (validation / training); the benchmark prompts are in
  neither. Live test-split style evaluation is not separate: the live prompts are held out from everything.
* 768 slots ran five modes only; 1,024+ and prefill-time prediction were not tested. At larger caches the earlier
  bottleneck study found prefetch has no headroom, consistent with the shrinking draft contribution at 768.
* `plan_fast`, `group_fastpath` and `async_remap` (host-overhead prototypes) were not used, matching the midterm path.
  The adaptive planner replaces the non-fast planning loop, so combining it with `plan_fast` was not evaluated.
* The next-pass Ridge head used for eviction in the earlier study (`enu_next`) was not tested: its artifact is not on this
  instance. It is the obvious next step for a draft-informed eviction rule.

## Running it (default behaviour is unchanged)

Default system, exactly as before: `benchmarks/capacity_experiment.py` without `--adaptive-file`, or any existing script;
`ResidencyScheduler` and its planning are not modified.

Opt-in new behaviour:

```bash
# 1. artifact: calibrator (validation) + reuse table (training) + named policies          (CPU, ~1 min)
.venv/bin/python -m baselines.policy.export --output experiments/policy_artifacts_v1.json --policies '{...}'
# 2. live: modes are head@policy; --eviction-rule enu builds the ENU state so LRU/ENU modes can share one session
PYTHONPATH=benchmarks:. OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 \
.venv-residency/bin/python benchmarks/capacity_experiment.py --slots 256 --out experiments/NEW_DIR \
  --modes demand@lru,new_ridge@lru,demand@enu,new_ridge@cal_enu_la1 --tokens 24 --repeats 2 --prompts 10 \
  --eviction-rule enu --adaptive-file experiments/policy_artifacts_v1.json
# 3. analysis (paired ratios, bootstrap)
.venv/bin/python -m baselines.policy.analyze_live experiments/NEW_DIR --ref demand@lru
```

* `residency/adaptive.py`: `install(scheduler, config)` / `uninstall(scheduler)` patch one scheduler instance; a config with
  `admission=false, eviction_rule='lru'` reproduces the default decisions exactly (tested). Use the patched `.venv-residency`
  for live runs.
* `baselines/policy/`: calibration and reuse-table fitting (`fit.py`), replay sweeps (`replay.py`), bootstrap
  (`bootstrap.py`), live analysis (`analyze_live.py`), artifact export (`export.py`).
* Replay hooks in `baselines/spice/simulate.py` (`adaptive`, `eviction_rule`, `per_segment`, all default off).
* Live runner: `benchmarks/capacity_experiment.py` gained `--adaptive-file` and `head@policy` modes; without them the code path is
  unchanged. Tests: `tests/test_adaptive.py` (13: calibrator, reuse table, equivalence to the default scheduler, ENU-built
  scheduler running LRU exactly, controller direction, uninstall).

## Cost

GPU: smoke test about 10 min; aborted run about 45 min; final sessions 44.6 + 41.7 + 24.7 min (about 1.9 h) plus
three startups of about 9 min each included in those wall times. Roughly 2.8 GPU-hours in total.

## Test status

Full CPU suite (`python -m unittest discover -s tests`): 363 tests, 360 pass, 3 errors. The three errors
(`test_async_benchmark` manifest test, two `test_system_benchmark` tests) are `FileNotFoundError` on
`experiments/residency_ridge_alpha10000_v1/draft_ridge.npz`, an older checkpoint not present on this instance; they do
not touch the modified code. Log: `experiments/policy_all_cpu_tests_v1.log`.

## Oracle and Belady references at 768 slots (live, added later) - SUPERSEDED, see 'Belady fix' below

Same protocol (10 prompts x 2 reps, 24 tokens, cold cache, one session, paired). Run: `experiments/policy_live_oracle_768_run.sh`,
output `experiments/policy_live_oracle_v1/slots768`. New opt-in modes in `benchmarks/capacity_experiment.py`: `oraclebel`
(true top-8 per layer prefetch + Belady eviction from the recorded trace) and `oraclexbel` (prefetch exactly the needed experts +
Belady). `residency.belady.FutureAccessIndex.from_records(..., any_capacity=True)` lifts the 8/64-slot guard for this study only.
Eviction rule is chosen per mode with `@lru`/`@enu` (an ENU-built session makes ENU the default; see "invalid first launch").

| Mode | vs default | 95% CI | mean ms | loads/request |
|---|---|---|---|---|
| demand@lru (default) | 1.000 | - | 9,611 | 11,878 |
| demand@enu | 0.801 | [0.776, 0.826] | 7,691 | 9,051 |
| **new_ridge@cal_enu_la1 (ours)** | **0.797** | [0.772, 0.822] | 7,653 | 9,067 |
| oracle@lru (true top-8, LRU) | 0.850 | [0.834, 0.866] | 8,156 | 10,244 |
| oracle@enu (true top-8, ENU) | 0.769 | [0.744, 0.794] | 7,379 | 9,068 |
| oraclebel@lru (true top-8 + Belady) | 0.673 | [0.648, 0.698] | 6,448 | 7,252 |
| oraclexbel@lru (exact prefetch + Belady) | 0.627 | [0.603, 0.653] | 6,012 | 7,285 |

All 10 prompts faster than the default in every row. Our best policy is 20.3% faster than the default; the oracle+Belady
references are 32.7% / 37.3% faster, so about 1.19x (true top-8 + Belady) to 1.27x (exact prefetch + Belady) faster than ours.
Loads: ours 9,067 vs 7,252-7,285 for the Belady rows (about 20% fewer).

Reading it: (1) a perfect predictor does not help without good eviction: oracle@lru (0.850) is slower than demand@enu (0.801) with no predictor at all. With ENU the true top-8 adds 3.2 points (0.769 vs 0.801); our draft admission adds 0.4 (0.797). (2) Most of the remaining gap to the references is the eviction rule: Belady with the same true top-8 prefetch
goes from 0.769 (ENU) to 0.673. Future-knowledge eviction is not deployable, but it says next-use estimation, not prefetch accuracy,
is what is left to win at 768 slots. (3) Offline (CPU) the same ordering holds: replay loads/pass at 768 slots, validation:
demand 597, ours 391, Belady lower bound 254 (`baselines/policy/belady_bound.py`; the bound is demand-loading Belady, a floor on
any policy's loads).

Caveats: Belady here is hybrid, not pure. About 47% of its evictions fall back to the default rule (3,048 fallback vs 3,436
lookups per request; fallbacks occur outside traced verify passes), so these rows are not the full offline optimum. Belady's lookups
scan about 750 candidates in Python and cost about 0.9-0.96 s of host time per request that is inside the measured latency, so a
cheaper implementation would look better than shown. "Oracle" prefetch is the recorded true top-8 per layer, so it is limited by
the roughly 16 distinct experts needed per layer; `oraclex*` prefetches exactly the needed set. Oracle rows use traces recorded from
the same prompts and run, so they are references, not deployable policies. One capacity, 10 prompts, batch 1.

Invalid first launch (kept as `experiments/policy_live_oracle_v1_aborted_enu_masked_belady`): the scheduler's ENU branch runs before the
Belady check, so in a session built with `--eviction-rule enu` plain `oracle` and `oraclebel` both evicted by ENU (identical results,
zero Belady lookups). Fixed by running oracle modes with `@lru` and checking the Belady lookup counters; no scheduler change.

## Ridge head vs whole-pass residual MLP (live, 768 slots; added later)

The residual head is `union_residual_rankloss` (`experiments/alternative_predictors_20261128_v1`; validation union Recall@8 0.4408 vs
Ridge 0.4346, both reproduced here in `baselines/policy/residual_head.py`). Same protocol, one session, paired
(`experiments/policy_live_residual_768_run.sh`, output `experiments/policy_live_residual_v1/slots768`). The residual head runs through
the repo's GPU CUDA-graph readout (BF16), wired into the capacity runner as mode `new_resid`; its calibrator is fitted on its own validation
scores (held-out calibration error 0.0008, Ridge 0.0004). Artifact: `experiments/policy_artifacts_both_v1.json` (`resid_*` policies).

| Mode | vs default | 95% CI | mean ms | loads | prefetches |
|---|---|---|---|---|---|
| demand@lru (default) | 1.000 | - | 9,646 | 11,878 | 0 |
| demand@enu (no predictor) | 0.800 | [0.776, 0.825] | 7,713 | 9,051 | 0 |
| Ridge, K=8, LRU (midterm policy) | 0.944 | [0.908, 0.978] | 9,113 | 11,551 | 2,056 |
| Residual MLP, K=8, LRU | 0.921 | [0.891, 0.947] | 8,885 | 11,275 | 1,975 |
| Ridge + calibrated admission + ENU + window 1 | 0.796 | [0.771, 0.821] | 7,670 | 9,067 | 528 |
| **Residual + calibrated admission + ENU + window 1** | **0.788** | [0.763, 0.814] | 7,596 | 9,062 | 619 |

Head against head, paired by prompt: residual vs Ridge under our best policy **0.990 [0.988, 0.992]**, faster on 10/10 prompts (74 ms per request);
under the midterm K=8/LRU policy **0.976 [0.967, 0.984]**, 10/10 (228 ms). Host-side predictor time per request (measured counters, not
identical scopes): Ridge about 32 ms (CPU), residual about 1.2 ms (GPU graph replay plus score readback), so about 31 of the 74 ms gain under the best policy
is predictor compute, the rest is better scores. The residual head issued 91 more prefetches per request (619 vs 528) at equal loads.
CPU replay predicted the same ordering with a smaller gap (modeled time 0.642 vs 0.644 at 768; 0.932 vs 0.935 at 64; validation split).
Caveats: one capacity (768), 10 prompts, 24 tokens, batch 1; the test split was not used for the head choice; predictor-time counters are host-side
and the two heads are counted differently (CPU compute vs GPU enqueue plus readback); the 256/64-slot live comparison was not run.

Decision (Dec 11): the residual MLP is now the default head of the policy tooling (`baselines.policy.replay/export --head` default `residual`;
Ridge reproduces all earlier results with `--head ridge`). Calibrator guard: `benchmarks/capacity_experiment.py:check_adaptive_head`
rejects a policy file calibrated for the other head. Default artifact: `experiments/policy_artifacts_residual_default_v1.json`. The midterm benchmark
path is unchanged on purpose. Note that every table above this section was produced with the Ridge head unless a row says residual.

## Belady fix (Dec 11): whole-request future, cheap lookups

The oracle+Belady rows above (0.673 and 0.627 at 768 slots) came from a hybrid implementation and should not be used as the final reference:
about 47% of its evictions fell back to the default rule (the oracle trace only covered the verify passes, so the prefill forward, where
a cold cache does about half of its evictions, had no future), and each lookup scanned the resident set in Python (about 0.9 s per request).
Both made the reference look weaker than a policy with the future readily available would be.

New implementation, `residency/future_belady.py` (opt-in; modes `oraclebel@lru` / `oraclexbel@lru` in `benchmarks/capacity_experiment.py`):
* The reference run records the routed experts of EVERY MoE layer call of the request, prefill included
  (`<trace>.full.jsonl`), and the replay uses them as the exact future, split into the same token groups as `execute_routed`.
* A victim is one masked argmax over the 6,144 (layer, expert) next-use values, advanced incrementally (about 19-22 us, flat in cache size, on
  CPU; the old lookup was about 260 us at 768 slots). Ties are all optimal with a known future, so the lowest index is taken.
* Never silent: every replayed call is compared with the recording; a mismatch or an exhausted trace is counted and the request falls back to the
  default rule, which marks the row `belady_ok=False` and prints a warning. "No evictable resident" (all protected by the planned prefetch set)
  is the default rule's own answer (skip the prefetch) and is not a failure; the first version got this wrong at 64 slots and the purity
  check caught it.
* Tests: `tests/test_future_belady.py`. On CPU the real scheduler with this trace reaches exactly the minimum number of loads computed by an independent
  Belady implementation (including a prefill that splits into several groups) at 40, 64 and 200 slots.

Live smoke (3 prompts, 1 rep): 768 slots, 8/8 Belady rows pure; 64 slots, 8/8 pure (the first 64-slot attempt, with the bug, is kept in
`experiments/belady_fix_smoke_v1/slots64_aborted_old_code_no_candidate_bug`). Residual lookup cost is logged per request:
about 140-175 ms (768 slots, about 3% of the request) and 285-430 ms (64 slots, about 3-4%). The first prompt at 768 slots went from 6,429 ms
(old hybrid) to 5,630 ms (true Belady), true oracle+Belady loads 6,435 vs 7,227. The final oracle+Belady numbers need the main sweep rerun.
