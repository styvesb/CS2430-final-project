CPU Ridge/MLP scaling study

Validation selected every alpha, MLP epoch, and final subset. Test was evaluated only after selection.json was frozen.

| Head | Requests | Passes | Alpha/epoch | R@8 | R@16 | Occ@8 | Oracle Occ@8 | Train/tune s | Peak RSS GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ridge | 350 | 25297 | 10000.0 | 42.6933% | 68.7397% | 51.3424% | 65.2272% | 76.9 | 3.17 |
| mlp | 350 | 25297 | 8 | 42.1900% | 67.6907% | 50.8755% | 65.2272% | 67.0 | 1.57 |
| ridge | 500 | 35820 | 10000.0 | 42.9530% | 69.2519% | 51.7432% | 65.2272% | 70.4 | 2.49 |
| mlp | 500 | 35820 | 6 | 42.5555% | 68.2977% | 51.4782% | 65.2272% | 69.1 | 1.80 |
| ridge | 1000 | 70815 | 3162.2776601683795 | 43.3328% | 69.9431% | 52.3059% | 65.2272% | 87.1 | 3.21 |
| mlp | 1000 | 70815 | 7 | 43.0609% | 69.2065% | 52.2501% | 65.2272% | 120.5 | 2.53 |
| ridge | 1463 | 103388 | 3162.2776601683795 | 43.4638% | 70.2043% | 52.4970% | 65.2272% | 101.4 | 3.91 |
| mlp | 1463 | 103388 | 6 | 43.2550% | 69.6078% | 52.4841% | 65.2272% | 141.1 | 3.21 |

Data-scaling findings:

- ridge: full-minus-original validation Recall@8 +0.770 percentage points; occurrence@8 +1.155 points. Validation-selected size: 1463.
- mlp: full-minus-original validation Recall@8 +1.065 percentage points; occurrence@8 +1.609 points. Validation-selected size: 1463.
- Best validation head/subset: ridge, 1463 requests. Compare the fixed-alpha reference table below to distinguish additional-data gains from alpha-selection gains.

Final test (one selected checkpoint per head):

- ridge, 1463 requests: recall8=43.2030%, recall16=69.8063%, occurrence8=52.2219%, oracle_occurrence8=64.8058%
- mlp, 1463 requests: recall8=42.9515%, recall16=69.1392%, occurrence8=52.1516%, oracle_occurrence8=64.8058%

Original sklearn Cholesky baseline reproduced: True; Recall@8=42.6933%, occurrence@8=51.3424%.

Ridge reference alpha=10,000 (validation):

| Requests | R@8 | R@16 | Occ@8 | Best alpha | Total tuning s |
|---|---:|---:|---:|---:|---:|
| 350 | 42.6933% | 68.7397% | 51.3424% | 10000 | 76.9 |
| 500 | 42.9530% | 69.2519% | 51.7432% | 10000 | 70.4 |
| 1000 | 43.3228% | 69.9252% | 52.3083% | 3162.28 | 87.1 |
| 1463 | 43.4386% | 70.1558% | 52.4814% | 3162.28 | 101.4 |

Batch-one CPU latency medians (microseconds; four threads):

| Head | Requests | Preprocessing | Prediction | Top-8 ranking |
|---|---:|---:|---:|---:|
| ridge | 350 | 270.58 | 2399.59 | 218.52 |
| mlp | 350 | 139.47 | 101.56 | 194.97 |
| ridge | 500 | 291.74 | 2426.83 | 223.04 |
| mlp | 500 | 142.24 | 101.73 | 194.85 |
| ridge | 1000 | 297.38 | 2402.66 | 224.22 |
| mlp | 1000 | 143.46 | 99.99 | 194.25 |
| ridge | 1463 | 296.86 | 2431.94 | 225.52 |
| mlp | 1463 | 142.33 | 101.65 | 194.70 |

Validation Recall@8 by layer quartile (layers 0–11, 12–23, 24–35, 36–47):

| Head | Requests | Q1 | Q2 | Q3 | Q4 |
|---|---:|---:|---:|---:|---:|
| ridge | 350 | 41.878% | 42.938% | 43.233% | 42.765% |
| mlp | 350 | 41.036% | 42.534% | 42.841% | 42.400% |
| ridge | 500 | 42.155% | 43.251% | 43.500% | 42.948% |
| mlp | 500 | 41.394% | 42.938% | 43.264% | 42.681% |
| ridge | 1000 | 42.549% | 43.634% | 43.919% | 43.273% |
| mlp | 1000 | 41.943% | 43.458% | 43.784% | 43.115% |
| ridge | 1463 | 42.680% | 43.788% | 44.063% | 43.370% |
| mlp | 1463 | 42.093% | 43.697% | 43.993% | 43.296% |

See comparison.csv for all eight experiments and separated preprocessing/prediction/ranking latency medians; per-subset *_results.json includes latency distributions, all tested alpha metrics, per-layer and quartile quality, training time, and process peak RSS (Linux post-exec VmHWM converted from KiB; avoids inherited pre-exec ru_maxrss).

Method: deterministic nested request subsets retain all original 350 training requests and add a seed-2430 shuffled prefix of new training requests. Both heads share exactly the same per-subset StandardScaler and pass indices. Validation/test remain the original 75 requests each. Ridge uses unnormalized SSE + alpha L2 and an unpenalized intercept. Cached centered Gram/cross products and eigendecomposition avoid repeated sufficient-statistic construction or redundant fits; numerical equivalence is tested against sklearn Cholesky. MLP: 4096 -> 256 ReLU -> 6144 logits, AdamW(lr=.001, weight_decay=.0001), unweighted binary cross-entropy, batches of 256, at most 40 epochs and patience 6 on validation Recall@8 then occurrence@8. Training shuffle/initialization seed is 2430. MLP BCE treats the targets as independent multi-label events; logits are ranked directly because sigmoid is monotonic.

Tie rules: predicted score descending then expert ID ascending for both heads. Oracle ranks occurrence frequency descending, first token position ascending, then expert ID ascending, matching residency.oracle.ranked_scores. Unique-demand recall divides total selected union-label hits by total union demands, not by pass count. Occurrence coverage divides selected routed occurrences by 24 occurrences per layer/pass. Oracle is a ground-truth upper bound on occurrence coverage, not a deployable predictor.

Limits: one seed and one held-out workload; multiple alpha/epoch/subset selections can overfit validation. New requests are screened public-source training data and differ in composition from the original set; size and composition effects cannot be separated. Existing unresolved source-family and multilingual semantic-leakage risks remain. Passes within a request are correlated; pass micro metrics are not independent samples. MLP uses the same epoch cap rather than identical optimizer-update counts across sizes; report achieved epochs/updates before attributing differences only to data. CPU training includes validation/early stopping or tuning; shared preprocessing is separately recorded in subset.json. Peak RSS is per fresh worker and includes mapped training data, validation, libraries and workspaces; it is not parameter memory. CPU latency uses 4 threads, 30 warmups, 300 batch-one repetitions on validation features; preprocessing, dense prediction and stable top-k are timed separately. It does not measure Qwen/EAGLE execution, expert transfers, or end-to-end inference speedup. The test set is used for two final frozen checkpoints only.

Artifacts: configuration.json, subsets.json, each subset/scaler.npz, ridge_best.npz, ridge_reference.npz, mlp_best.npz, mlp_history.json, ridge_results.json, mlp_results.json, baseline_reproduction.json, selection.json, test_results.json, comparison.csv, scaling.png. Checkpoints are NumPy NPZ arrays with saved preprocessing; no model weights or runtime are loaded. Original input artifacts are read-only.

Reproduce: OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 .venv/bin/python -m prediction.scaling --dataset experiments/vpr_merged_20261106_v1/eagle3_expert_demand_v3.npz --output experiments/vpr_prediction_scaling_reproduced_v1. Use a fresh output directory. Run focused tests first with .venv/bin/python -m unittest discover -s tests -p test_prediction_scaling.py -v.

Final artifact audit passed; no test predictions were rerun. Ten focused CPU tests passed. Tidy supplementary tables: alpha_search.csv (every tested alpha), ridge_reference.csv, mlp_epochs.csv, validation_layers.csv.

The superseded v1 partial run is preserved. Its ru_maxrss included inherited pre-exec memory; v2 uses the correct Linux post-exec VmHWM. Input caches were reused without changes; all final eight models were trained in v2, with unchanged settings. The requested plot required installing matplotlib 3.11.2; training did not modify collector, dataset, runtime, or vLLM.

Final v2 run wall time: 765.5s (12.76 minutes), excluding reused cache preparation; summed worker training/tuning time 733.6s. Maximum worker peak RSS 3.91 GiB. The 350-request Ridge measurement includes its necessary extra sklearn baseline reproduction fit.

The saved Ridge path computes centered Gram/cross products in float64 from float32-centered features/targets, then exports float32 coefficients. This is the same unnormalized Ridge objective, with improved accumulation precision. The original sklearn float32 Cholesky fit reproduced the historical baseline; the optimized saved 350-request reference matches its Recall@8 and occurrence coverage exactly, with a one-hit numerical difference at Recall@16. Focused tests verify score equivalence within documented tolerances.

Interpretation: additional training data improves both heads on the fixed validation workload. MLP benefits more in absolute gain (+1.065 vs +0.770 Recall@8 percentage points), but Ridge remains stronger at every size and on final test. Full-data occurrence coverage is nearly tied on validation (52.4970% Ridge vs 52.4841% MLP). Alpha tuning adds only 0.0252 Recall@8 percentage points beyond the full-data alpha=10,000 reference, so most of the measured Ridge gain is associated with expanded training data rather than alpha tuning. These are modest point estimates without multi-seed uncertainty analysis.

Both heads are weakest in the first layer quartile and strongest in the third. For full data, Ridge/MLP Recall@8 is 42.680%/42.093% in layers 0–11 and 44.063%/43.993% in layers 24–35; the largest MLP deficit is early in the network. All layer and quartile metrics are saved. The MLP checkpoint contains 2,627,840 parameters versus Ridge’s 25,171,968, helping explain lower CPU projection cost. This is a head-level measurement, not a Qwen/EAGLE inference speedup.

The test result compares only the two validation-selected full-data heads. No 350-request test baseline or test-set scaling curve was evaluated, so the study does not establish a test-set gain from expanding training data. No test results informed model, alpha, epoch or subset selection.

Final audit command: OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 .venv/bin/python -m prediction.audit_scaling experiments/vpr_prediction_scaling_20261106_v2. It audits saved results and exports supplementary tables without rerunning test predictions.
