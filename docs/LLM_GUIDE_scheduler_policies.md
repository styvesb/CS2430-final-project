# Guide for an LLM agent: scheduler/eviction policies (summary, usage, results)

Audience: an LLM asked to run or test this code. Full detail: `docs/results/scheduler_policy_study.md`.
Read `AGENTS.md` first: **never start GPU work (vLLM, model load, benchmarks) without explicit user approval**; CPU
checks and unit tests are fine. Do not commit, push, or delete experiment outputs without approval.

## What this is
Project: do EAGLE-3 draft representations help decide which Qwen3-30B-A3B MoE experts stay on the GPU
(expert offloading: all experts in pinned host RAM, bounded GPU slot pool, 9 MiB/expert, batch 1, verify pass = 3 positions)?
Study (Dec 2026): opt-in improvements to the residency scheduler, measured live on one L40S.

## The default is untouched
Anything run without `--adaptive-file` behaves as the original (K=8 draft-head prefetch, 4-layer window, LRU).
New behaviour is opt-in and lives in:
- `residency/adaptive.py`: `install(scheduler, AdaptiveConfig)` / `uninstall(scheduler)` patch one scheduler instance.
  Config: calibrated cost-aware admission (prefetch iff p_need - w*p_victim > 0.887 + margin), eviction rule
  (`lru` | `enu` = expected-next-use), lookahead window, optional precision controller.
- `baselines/policy/`: `fit.py` (isotonic calibrator + reuse-by-age table), `replay.py` (CPU replay sweeps),
  `bootstrap.py`, `export.py` (writes the policy artifact JSON), `analyze_live.py` (paired live analysis).
- `baselines/spice/simulate.py` (replay hooks `adaptive`, `eviction_rule`, `per_segment`; default off) and
  `benchmarks/capacity_experiment.py` (`--adaptive-file`, mode syntax `head@policy`, `--eviction-rule enu`).
- Other baselines (all "-style" reimplementations): `baselines/moeinf/` (MoE-Infinity-style), `baselines/history/`
  (previous-pass, EMA, Ridge+history blend), SPICE-style in `baselines/spice/`. SP-MoE was deleted (does not fit a
  1-layer EAGLE-3 draft; chance-level), SeqMoE/Eliseev skipped (need inputs we lack).

## Default head: whole-pass residual MLP (Ridge stays available)
Since Dec 11 the default draft head for the policy tooling is the whole-pass residual MLP (`union_residual_rankloss`,
validation union Recall@8 0.4408 vs Ridge 0.4346, GPU graph readout). Best live (768 slots): residual + calibrated admission + ENU +
1-layer window is 0.788x the default vs 0.796x with Ridge (paired 0.990 [0.988, 0.992], 10/10 prompts).
- Replay and export default to `--head residual`; pass `--head ridge` to reproduce every earlier Ridge result.
- Live mode: `new_resid@<policy>`; Ridge is `new_ridge@<policy>`. Use `experiments/policy_artifacts_residual_default_v1.json`
  (policies `lru, enu, cal, cal_enu, cal_enu_la1, cal_enu_la2`, calibrated on the residual head). The runner refuses a calibrator fitted
  for the other head (`head_name` in the file; files without it are Ridge; `policy_artifacts_both_v1.json` is `mixed`, with `resid_*` names).
- NOT changed: the midterm benchmark path (`residency/system_benchmark.py` heads and its saved results) so the midterm numbers stay reproducible.
- Only validated live at 768 slots (10 prompts); 64/256 live and the test split were not run for the head comparison.

## Named policies in `experiments/policy_artifacts_v1.json` (Ridge artifact; gitignored; regenerate with `baselines.policy.export --head ridge`)
`lru` (default decisions), `enu` (ENU eviction only), `cal` (calibrated admission, LRU), `cal_enu` (window 4),
`cal_enu_la1` (**best**, window 1), `cal_enu_la2`, `cal_enu_ctrl` (adds controller; no gain).
Modes: `demand@lru` (current default), `demand@enu`, `new_ridge@lru` (midterm K=8 policy), `new_ridge@cal_enu_la1`, etc.

## How to run

CPU tests (safe, ~3 min): `.venv/bin/python -m unittest discover -s tests -p "test_*.py"`.
Expected: 363 tests, 360 pass; 3 errors are `FileNotFoundError` for `experiments/residency_ridge_alpha10000_v1/draft_ridge.npz`
(old checkpoint absent; in `test_async_benchmark`, `test_system_benchmark`; unrelated). Policy tests: `python -m unittest tests.test_adaptive` (13).

CPU replay (safe; modelled time, not latency): `.venv/bin/python -m baselines.policy.replay --help`
(suites `core, core2, ideas34, final, window, controller`; `--policies` is **';'-separated**, names contain commas;
`--split validation|test`; test split must be run once with frozen settings).

Live GPU (**needs user approval; ~10 min startup + ~25-45 min per session**, use `.venv-residency/bin/python`,
the `.venv` has unpatched vLLM and will OOM):
```bash
cd /home/ubuntu/cs2430-project
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 PYTHONPATH=benchmarks:.
.venv-residency/bin/python -u benchmarks/capacity_experiment.py --slots 256 --out experiments/NEW_DIR \
  --modes demand@lru,demand@enu,new_resid@cal_enu_la1 --tokens 24 --repeats 2 --prompts 10 \
  --eviction-rule enu --adaptive-file experiments/policy_artifacts_residual_default_v1.json
.venv/bin/python -m baselines.policy.analyze_live experiments/NEW_DIR --ref demand@lru
```
Always use a new `--out` directory (never overwrite results). Reference scripts: `experiments/policy_live_v1_run.sh`.
Rebuild the artifact (CPU): `.venv/bin/python -m baselines.policy.export --help`.
Key data: dataset `experiments/vpr_merged_20261106_v1/eagle3_expert_demand_v3.npz` (114,172 passes; 103,388/5,409/5,375
train/val/test), Ridge head `experiments/vpr_prediction_scaling_20261106_v2/1463/ridge_best.npz`.

## How good is it (live, 10 held-out prompts, 24 tokens, paired; latency ratio vs default `demand@lru`, lower = faster)

| Policy | 64 slots | 256 slots | 768 slots |
|---|---|---|---|
| midterm K=8, LRU | 1.014 | 0.971 | 0.946 |
| ENU eviction only (no predictor) | 0.983 | 0.885 | 0.802 |
| **cal_enu_la1** | **0.966 [0.961,0.970]** | **0.874 [0.865,0.883]** | **0.799 [0.774,0.824]** |

- Time saved per request, best vs default: ~0.4 s / 1.4 s / 1.9 s (3.4% / 12.6% / 20.1%); faster on 10/10 prompts.
- Most of the gain is ENU eviction (no draft info). The draft adds 1.3-1.7 points over ENU at 64/256 slots (CI excludes
  1), ~0.4 at 768 (borderline). K=8 fixed prefetch is harmful at small capacity and worse than ENU alone when combined with ENU.
- Window 1 beat 2 and 4. Online precision controller: no gain. Calibrated admission needs victim weight ~0.1 (>=0.25 stops prefetching).
- CPU replay (modelled) overstates gains at small capacity (ENU 0.955 replay vs 0.983 live at 64 slots); it matches test
  split to ~0.005 of validation.

## Caveats when testing
- 10 prompts, batch 1, cold cache before each request, one L40S; capacities ran in separate sessions.
- Calibrator fitted on the validation split; live prompts are in no split. Replay test-split result: run once.
- Planning host cost matters: the adaptive planner skips candidates with p <= threshold before any victim search
  (removing a ~6% slowdown found live). Watch per-request planning time if you change it.
- The runner asserts token IDs and speculative work equal the reference; a failure there means a bug, not noise.
- Not tested: `enu_next` (next-pass head eviction; artifact missing), >768 slots, prefill-time prediction, combination with `plan_fast`.

## Oracle / Belady references at 768 slots (live; FIRST VERSION, superseded: see 'Belady fix' in the study report)
Modes `oracle@lru|enu`, `oraclebel@lru`, `oraclexbel@lru` (always add `@lru` for Belady modes: an ENU-built session otherwise
masks Belady; check `belady_lookup_calls > 0` in request diagnostics). Ratios vs default: ours 0.797, oracle@enu 0.769,
oraclebel@lru 0.673, oraclexbel@lru 0.627. Belady is hybrid (about 47% fallback evictions) and costs about 0.9 s/request of host lookup.
Offline Belady load bound at 768 slots: 254 loads/pass vs 391 for ours (`baselines/policy/belady_bound.py`).

Belady fix (Dec 11): `residency/future_belady.py` records every MoE layer call (prefill included) and replays it as the exact future;
lookups are vectorised (about 20 us). Use `oraclebel@lru` / `oraclexbel@lru`; a row is only valid if `belady_ok` is true
(every recorded call replayed, zero fallbacks). Numbers quoted above for oraclebel/oraclexbel come from the old hybrid; rerun them.

## Final live sweep (Dec 11)

See `docs/results/final_sweep.md`: live latency vs cache size (1%-48% of experts) for default, ENU only, midterm K=8, ours and
oracle+Belady, ablation, held-out prompts, time breakdown. Re-run: `experiments/sweep_main_run.sh` (about 8.5 h, writes new
directories only), then `benchmarks/sweep_analysis.py` and `benchmarks/sweep_figures.py`. Capacities above 1,023 slots need
`--page-slots 992 --kv-cache-memory-bytes 2147483648` (kernel limit of 1,023 experts per call). Do not run CPU replays while
live sessions run: they inflate host-bound timings by up to 2x.
