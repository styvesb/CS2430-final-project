# Trained artifacts for the live runs

Small trained files needed by the live policies (the full experiment outputs stay out of git). Copy them to the paths the
run scripts expect:

```
mkdir -p experiments/alternative_predictors_20261128_v1/union_residual_rankloss experiments/draft_evict_v1
cp artifacts/union_residual_rankloss/best.pt experiments/alternative_predictors_20261128_v1/union_residual_rankloss/
cp -r artifacts/learned_v1_dist artifacts/learned_v1_dist_nodraft experiments/draft_evict_v1/
```

- `union_residual_rankloss/best.pt`: the residual-MLP draft head used by the final-report policy (`new_resid`).
- `learned_v1_dist/`: learned draft-informed eviction scorer (`+lrn` mode). It ALSO needs the four ridge heads
  `heads_fold0.npz` ... `heads_fold3.npz` (302 MB each, too large for git); their SHA-256 sums are in
  `learned_v1_dist/heads_fold_sha256.txt`. Download them from the GitHub Release `learned-eviction-v1`
  (`gh release download learned-eviction-v1 --repo styvesb/CS2430-final-project --dir experiments/draft_evict_v1/learned_v1_dist`)
  or copy them from the original instance and put them in
  `experiments/draft_evict_v1/learned_v1_dist/`.
- `learned_v1_dist_nodraft/`: the no-draft control scorer (`+lrnnd` mode); complete as is.

Model weights are not here: download Qwen3-30B-A3B and the AngelSlim EAGLE-3 draft from Hugging Face into `models/`.
Check files with `sha256sum -c SHA256SUMS` from this directory.
