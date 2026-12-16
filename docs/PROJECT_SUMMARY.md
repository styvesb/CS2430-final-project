# CS2430 project summary: draft-guided expert residency (final state, Dec 13, 2026)

This file is the single entry point for teammates (and their coding assistants). It says where things are, how to run
them, what we built, what we tested and what we found. Numbers are live measurements on one L40S unless marked "replay".

---

## 1. Quick reference

| What | Where |
|---|---|
| **Final report (PDF)** | `reports/final/build/main.pdf` |
| Final report sources | `reports/final/` (`main.tex`, `sec_intro.tex`, `sec_design.tex`, `sec_eval.tex`, `sec_related.tex`, `sec_limits.tex`, `sec_appendix.tex`, `references.bib`) |
| Report figures and tables (generated) | `reports/final/figures/`, `reports/final/tables/`; scripts `reports/final/make_figures.py`, `make_tables.py` |
| Git branch | `main` on `github.com/styvesb/CS2430-final-project` (the team branch `feature/verify-pass-residency` was merged on Dec 15) |
| vLLM fork (submodule) | `runtime/vllm`, branch `feature/cpu-backed-experts` on `github.com/styvesb/vllm` |
| Live runner (all live experiments) | `benchmarks/capacity_experiment.py` |
| Residency runtime (cache, scheduler, admission) | `residency/` (`scheduler.py`, `cache.py`, `adaptive.py`, `live_predictors.py`) |
| Policies, baselines, learned eviction | `baselines/policy/` (`learned_evict.py`, `learned_live.py`, `learned_train.py`, `learned_mlp.py`, `draft_evict_study.py`, `replay.py`) |
| Live run scripts + frozen admission policies | `scripts/run/` (`sweep_main_run.sh`, `live_learned_run.sh`, `policy_artifacts_sweep_v1.json`, `README.md`) |
| Small trained artifacts (in git) | `artifacts/` (draft head `best.pt`, eviction scorers); see `artifacts/README.md` |
| Large ridge heads for learned eviction | GitHub Release `learned-eviction-v1` (4 x 302 MB) |
| Result write-ups | `docs/results/final_sweep.md` (main live sweep), `docs/results/scheduler_policy_study.md` (admission/ENU study), `docs/results/draft_informed_eviction.md` (draft-informed eviction, replay), `docs/results/live_learned_eviction.md` (learned eviction, live) |
| Prompts / splits | `prompts/workload_v2.jsonl` (train / validation / test by prompt and topic family) |
| Not in git | `models/` (weights), `experiments/` (all run outputs), traces, datasets |

### Setting up a new instance
```bash
git clone git@github.com:styvesb/CS2430-final-project.git && cd CS2430-final-project
git submodule update --init runtime/vllm            # vLLM fork with our hooks; build/install it into .venv-residency (scripts/setup_residency_env.py, docs/runtime.md)
hf download Qwen/Qwen3-30B-A3B --local-dir models/qwen3-target
hf download AngelSlim/Qwen3-a3B_eagle3 --local-dir models/eagle3-draft
# trained artifacts expected by the live scripts
mkdir -p experiments/alternative_predictors_20261128_v1/union_residual_rankloss experiments/draft_evict_v1
cp artifacts/union_residual_rankloss/best.pt experiments/alternative_predictors_20261128_v1/union_residual_rankloss/
cp -r artifacts/learned_v1_dist artifacts/learned_v1_dist_nodraft experiments/draft_evict_v1/
gh release download learned-eviction-v1 --repo styvesb/CS2430-final-project --dir experiments/draft_evict_v1/learned_v1_dist
```
Two Python environments: `.venv` (CPU work: tests, replay, training, figures) and `.venv-residency` (patched vLLM; the only
environment for live GPU runs).

### Running things
- **CPU tests:** `PYTHONPATH=.:benchmarks .venv/bin/python -m unittest discover -s tests -p "test_*.py"` (386 tests; 3 old
  benchmark tests need a local experiment file and error without it). New-module tests:
  `tests/test_learned_live.py`, `tests/test_learned_evict.py`, `tests/test_draft_evict.py`.
- **Final sweep of our policy (GPU, ~4 h, Default + Ours at 11 sizes):** `scripts/run/sweep_final_run.sh`.
- **Earlier sweep of the other policies (GPU, ~8.5 h):** `scripts/run/sweep_main_run.sh` (ENU, admission + ENU, top-8, oracle, ablation).
- **Held-out comparison with no-draft control (GPU, ~3.6 h for 3 cache sizes):** `scripts/run/live_learned_run.sh`.
- **Merged analysis for the report:** `.venv/bin/python benchmarks/sweep_analysis_final.py --out <new dir>`, then
  `reports/final/make_figures.py` / `make_tables.py --analysis <dir>` (the report uses `experiments/sweep_analysis_final_v1`).
- **One live session by hand** (example: 10% of experts, held-out prompts):
  ```bash
  PYTHONPATH=benchmarks:. .venv-residency/bin/python -u benchmarks/capacity_experiment.py --slots 614 \
    --out experiments/my_run/slots614 --eviction-rule enu --adaptive-file scripts/run/policy_artifacts_sweep_v1.json \
    --modes demand@lru,new_resid@resid_cal_enu_la1,new_resid@resid_cal_enu_la1+lrn \
    --learned-dir experiments/draft_evict_v1/learned_v1_dist --learned-gpu \
    --tokens 24 --prompts 30 --repeats 2 --prompt-file prompts/workload_v2.jsonl --prompt-split test
  ```
  Mode names: `demand@lru` = default (demand loading, LRU); `demand@enu` = ENU eviction only; `new_resid@resid_cal_enu_la1`
  = admission + ENU; `new_resid@resid_cal_enu_la1+lrn` = **our policy ("Ours" in the report)**; `...+lrnnd` = no-draft control
  (needs `--learned-dir-nodraft`); `oraclexbel@lru` = exact-future oracle + Belady. Each session loads the model
  (~9 min) and refuses to overwrite an existing output directory.
- **Analyze a live session:** `.venv/bin/python -m baselines.policy.analyze_live_learned experiments/<run>/slots614`
  (paired latency ratios with bootstrap CIs over prompts).
- **Replay (CPU, modeled time):** `python -m baselines.policy.replay --suite final --split validation` and
  `python -m baselines.policy.draft_evict_study --help` (learned/formula eviction variants).

**Practical cautions.** Pause other CPU-heavy jobs during live runs (they inflated host-bound latency up to 2x). Caches
above 1,023 slots need `--page-slots 992 --kv-cache-memory-bytes 2147483648` (kernel limit). Never evaluate on the test
split while choosing settings.

---

## 2. Problem and setup

Qwen3-30B-A3B has 48 MoE layers x 128 experts (8 active per token); the 6,144 experts (54 GiB in BF16) do not fit on one
48 GB L40S, so they live in pinned host memory and are copied over PCIe (about 0.7 ms each) into a pool of GPU slots
when needed. With EAGLE-3 speculative decoding (2 draft tokens, 3 positions verified per pass), the draft runs before
every verification pass. **Question:** can the draft's hidden states help decide which experts to keep on the GPU
(prefetch and eviction)?

Setup: vLLM 0.32.0 fork, one L40S (AWS g6e), batch size 1, greedy decoding, cold expert cache per request. Data: 1,613
requests split by prompt and topic family into 1,463 train / 75 validation / 75 test.

## 3. What we built

1. **CPU-backed expert residency in vLLM.** One pool of S GPU slots for all layers; router output unchanged; expert IDs
   remapped to slots; async copies on a dedicated stream; paged pools for caches above the kernel's 1,023-expert limit.
2. **Draft head + calibration.** A residual-MLP head reads both draft hidden states and scores all 48x128 experts once per
   pass (~1.2 ms as a CUDA graph); an isotonic calibrator turns scores into probabilities.
3. **Cost-aware admission.** A prefetch costs ~0.89 of a miss, so we prefetch expert e (displacing v) only if
   `p_e - 0.1 * p_v > 0.887`. Prefetch window: next layer only.
4. **ENU eviction** (expected next use): evict the resident with the largest `layer distance + 48 * (1/use_rate - 1)`.
   Uses no draft information.
5. **Learned draft-informed eviction.** Two small MLPs predict, for every expert, how many passes it will stay
   idle (0-16), from its use history plus two draft-based scores (ridge heads: used in this pass / in the next pass).
   Victim = largest `distance + 48 * E[min(idle, 4)]`. Trained on training requests only; draft scores out-of-fold by
   topic family. Final implementation scores all experts once per pass on the GPU and ranks eviction candidates once per
   layer (same decisions as the direct version, ~0.2 s host time per request instead of ~1 s). Paged pools: exact
   argmax within the admitted expert's page.
6. **Our policy ("Ours" in the final report)** = draft head + calibrated admission + learned draft-informed eviction +
   1-layer window. "Admission + ENU" is the same policy with plain ENU eviction (an ablation step).
7. **Reference points:** default (demand + LRU), draft top-8 prefetch with LRU, exact-future oracle + Belady eviction
   (planning time included), and replay reimplementations of SPICE-, MoE-Infinity- and previous-pass-style predictors.

**Improvements over our earlier (pre-final) system**, which prefetched the draft's top 8 experts per layer with LRU and
was no faster than demand loading: residual-MLP head instead of ridge, calibration, cost-aware admission instead of a
fixed budget, ENU instead of LRU, 1-layer window, paged pools for large caches, an exact-future oracle that pays for its
own planning, reimplemented baselines under one cost model, held-out live evaluation, and the learned draft-informed
eviction with a no-draft control.

## 4. What we tested (and how)

- **Main live sweep:** 11 cache sizes (1% to 48% of experts: 61 to 2,976 slots), 10 benchmark prompts x 3 repetitions x 24
  tokens, policies interleaved per prompt. Ours + default: one session per size (Dec 13, `experiments/live_final_v1`);
  the other policies: earlier sessions (Dec 11, `sweep_live_v1`, `sweep_fine_v1`), each relative to its own default
  (default latency differed by <0.6% between sessions). Cross-session comparisons use ratios to each session's default.
- **Ablation** at 2%, 8%, 32%: add calibrated admission, ENU, 1-layer window, learned eviction one at a time.
- **Held-out generalization:** 30 test-split prompts (24 tokens) + 5 at 96 tokens, at 4%, 10%, 16%, settings frozen first.
- **Replay** (CPU, same scheduler code, modeled time) for baselines we cannot run live and for hit rates.
- **Learned eviction:** replay on validation (selection) and test (once); then live on held-out prompts at 4%, 10%, 16%
  with a **no-draft control** (same model trained without the draft scores), all modes paired in one session per size.
- **Checks:** every mode in every session produced output tokens identical to the default (0 mismatches); oracle rows
  replay the whole request with 0 fallbacks; paired ratios with 95% bootstrap CIs over prompts (10,000 resamples, seed
  2430); 386 CPU unit tests.

## 5. Results

**Main result (live, benchmark prompts, ratio to the default; lower is faster).**
- Our policy is faster than the default at every size up to 32% and ties at 48%.
- Best at **10% of experts (614 slots): 0.712 [0.695, 0.733], i.e. 28.8% faster (3.1 s per request)**; held-out prompts at
  10%: **0.658 (34% faster)**. (Admission + ENU alone: 0.743 / 0.686.)
- Gain grows to ~12% of experts, then drops sharply: LRU gets no reuse until the cache holds about one pass of experts
  (cyclic layer scan), so our advantage peaks just below that size.

**Where the gain comes from.**
- **Eviction is most of it:** ENU alone (no draft) gets most of the improvement.
- The draft adds **3-6%** on top of ENU alone at 1-16% of experts: calibrated admission 1.3-2.5%, learned eviction a further
  0.7-4.9% (2-16%; none at 1%, 1% at 32%). At 48% nothing helps.
- Draft top-8 prefetch with LRU is no faster than the default at small caches: a prefetch costs almost as much as a miss.

**Learned draft-informed eviction (live, held-out prompts, ratio to admission + ENU, same session).**

| Cache | With draft | No-draft control | Replay predicted |
|---|---|---|---|
| 4% (246 slots) | **0.983** [0.978, 0.988] | 1.003 | 0.963 |
| 10% (614 slots) | **0.959** [0.949, 0.969] | 0.999 | 0.892 |
| 16% (983 slots) | **0.959** [0.948, 0.970] | 0.997 | 0.859 |

- 2-4% faster than admission + ENU, 3-7% fewer expert copies; the no-draft version is not faster, so **the gain comes from the
  draft information**. The 96-token runs (5 prompts) agree.
- The first (expensive, ~1 s/request) implementation gave no gain; only the cheap version shows it.
- Replay overstated the gain by roughly 3x.

**Baselines and oracle.**
- Replay: ours has the lowest modeled time at every cache size; history-based predictors are often slower than demand
  loading; SPICE-style is the most accurate predictor but gains little (and needs 4.6 ms of GPU time per layer).
- The exact-future oracle is ~27% faster than ours at 10%: the remaining headroom is in predicting **when** experts will be
  needed again (next-use estimation), not in raw prediction accuracy.

**Overall conclusion.** Draft states help, but modestly: most of the achievable gain comes from a better eviction rule
that needs no draft; the draft adds 3-6% on top, as an admission filter and as an input to learned eviction.

## 6. Limitations

One GPU, model and draft; batch size 1; cold caches; short generations (24/96 tokens). Our policy and the other policies were measured in different sessions on
the benchmark prompts (same-session only on held-out prompts). Replay overstates gains and does not charge predictor compute; baselines are our
reimplementations. The remaining scorer host cost is ~0.2 s per request.

## 7. Possible next steps

Better next-pass prediction from the draft (in replay, exact next-pass knowledge in eviction is worth clearly more than our
learned model), cutting the remaining host cost, batched / multi-request serving, warm caches and longer outputs.
