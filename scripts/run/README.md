# Live run scripts (GPU)

Copies of the scripts behind the final report's live results. Run from the repository root with the patched
runtime environment (`.venv-residency`). Each session loads the model (about 9 minutes) and writes a new directory under
`experiments/`, refusing to overwrite an existing one.

- `sweep_main_run.sh`: main capacity sweep (default LRU, ENU only, draft top-8, ours, oracle+Belady), about 8.5 GPU-hours.
- `live_learned_run.sh`: learned draft-informed eviction (`+lrn`) and its no-draft control (`+lrnnd`) at 4%, 10% and 16%
  of experts on held-out prompts, about 3.6 GPU-hours.
- `policy_artifacts_sweep_v1.json`: the frozen admission policies (calibrators, reuse tables) used by both scripts.

Not in git (too large or generated; copy them from the original instance or regenerate):
- model weights under `models/` and the vLLM fork under `runtime/vllm` (submodule, see `scripts/setup_residency_env.py`);
- the residual draft head checkpoint `experiments/alternative_predictors_20261128_v1/union_residual_rankloss/best.pt`;
- the learned eviction scorers `experiments/draft_evict_v1/learned_v1_dist{,_nodraft}/` (`ahead.pkl`, `ran.pkl`,
  `prior_freq.npy`, and for the draft version `heads_fold*.npz`, about 1.2 GB). Retrain with
  `python -m baselines.policy.learned_train` and `python -m baselines.policy.learned_mlp` (CPU, needs the merged dataset).
