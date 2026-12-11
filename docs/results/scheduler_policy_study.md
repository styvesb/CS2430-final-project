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
