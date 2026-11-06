Measured evidence summary

Audit addendum: use `tables/audited_gpu_summary.csv` for explicit pooled median/p95, paired prompt-median ratios, reciprocal speedups, TTFT/TPOT and transfer/cache statistics. Lower paired latency ratio is better; it is not a speedup. Pooled medians and paired ratios can give opposite directions on this heterogeneous workload. At 64 slots MLP's pooled median is 11.050 s versus demand's 11.213 s, while its paired ratio is 1.009062 (95% prompt-bootstrap interval 0.997198–1.021309). Thus the data do not establish a paired MLP advantage over demand at 64 slots. At 8 slots its paired ratio is 1.070190 (1.056153–1.084459), indicating higher latency on this workload.

Direct comparisons: MLP has approximately 0.655% lower paired latency than old Ridge at 64 slots and 0.337% lower at 8 slots. New Ridge differs from old Ridge by −0.181% and +0.029%, respectively; both intervals include equality. See `tables/audited_head_comparisons.csv`. These small effects are conditional on ten prompts and the deterministic execution order.

At eight slots learned heads transfer about 229 GiB/request versus demand's 208 GiB, with only 47–48% of speculative loads used. At 64 slots learned heads transfer about 126 GiB versus 120 GiB, with 80–82% used. The recorded counters support extra transfers and unused prefetches as costs; causal GPU stall/overlap attribution remains unresolved. Offline recall gains alone do not establish runtime benefits.

`AUDIT_REPORT.md` documents corrections, source checks and remaining evidence limits. The table below retains the original pooled medians and explicitly defined paired ratio; the audited tables additionally supply tail metrics and speedups.

Dataset: 1,613 requests, 114,172 aligned passes; 1,463/75/75 train/validation/test requests. Source: experiments/vpr_merged_20261106_v1/validation_report.json.

Offline prediction: expanded data improves both heads. Full-data Ridge validation Recall@8 43.4638%, MLP 43.2550%; their frozen final test results are 43.2030% and 42.9515%. MLP gains more from expanding training data (+1.065 vs +0.770 percentage points on validation), while Ridge remains more accurate. These are offline metrics, not system speedups. Sources: tables/offline_scaling.csv and source-linked results_master.csv.

New GPU system measurements (complete matrices only):

| Slots | Mode | n | Median E2E s | Paired latency ratio to demand | 95% prompt-bootstrap interval | Mean H2D GiB |
|---:|---|---:|---:|---:|---:|---:|
| 64 | demand | 30 | 11.2128 | 1.0000 | [1.0000, 1.0000] | 119.725 |
| 64 | old_ridge | 30 | 11.0988 | 1.0157 | [1.0024, 1.0294] | 126.295 |
| 64 | new_ridge | 30 | 11.0652 | 1.0139 | [1.0005, 1.0278] | 126.079 |
| 64 | new_mlp | 30 | 11.0498 | 1.0091 | [0.9972, 1.0213] | 125.796 |
| 64 | oracle | 30 | 10.7081 | 0.9545 | [0.9530, 0.9562] | 118.041 |
| 64 | belady | 30 | 10.6538 | 0.9498 | [0.9482, 0.9515] | 117.371 |
| 8 | demand | 30 | 17.4627 | 1.0000 | [1.0000, 1.0000] | 207.669 |
| 8 | old_ridge | 30 | 19.1267 | 1.0738 | [1.0595, 1.0886] | 229.583 |
| 8 | new_ridge | 30 | 19.1029 | 1.0741 | [1.0589, 1.0899] | 229.606 |
| 8 | new_mlp | 30 | 19.0351 | 1.0702 | [1.0562, 1.0845] | 229.141 |
| 8 | oracle | 30 | 17.8423 | 1.0157 | [1.0107, 1.0210] | 216.381 |
| 8 | belady | 30 | 17.8464 | 1.0160 | [1.0109, 1.0213] | 216.381 |

64-slot guided heads: old_ridge: +1.57% paired latency change vs demand; new_ridge: +1.39% paired latency change vs demand; new_mlp: +0.91% paired latency change vs demand. These are within-workload measurements.

8-slot guided heads: old_ridge: +7.38% paired latency change vs demand; new_ridge: +7.41% paired latency change vs demand; new_mlp: +7.02% paired latency change vs demand. These are within-workload measurements.

Historical, single-prompt evidence (kept separate):

| Historical mode | Median s | n |
|---|---:|---:|
| historical_async_demand | 11.671456 | 5 |
| historical_old_ridge | 11.680996 | 5 |
| historical_oracle_k8 | 11.087274 | 5 |
| historical_async_demand_o4 | 11.656640 | 5 |
| historical_oracle_k8_o4 | 11.067623 | 5 |
| historical_oracle_k8_belady | 11.030066 | 5 |

Research hypotheses and evidence status:
- EAGLE draft representations predict next-verification expert demand: supported by held-out offline prediction; fixed source families and one-seed limits remain.
- More training data improves prediction: supported on fixed validation requests; no test-set scaling curve was measured.
- Better offline prediction reduces transfers and request latency: assess only from the new paired system table; offline recall alone does not establish it.
- Future knowledge can improve residency: offline Oracle-K8 is an information upper bound; measured oracle replay includes scheduling/lookup cost and is not deployable guidance.
- Belady can reduce avoidable evictions: CPU replay/legality gates pass at 8 and 64 slots; live GPU gates are recorded separately in each capacity correctness artifact. This is not an unconstrained global optimum or a deployable online algorithm.
Hypothesis sources: README.md overview and PREDICTOR_INTEGRATION_PLAN.md sections on bounded guided admission. Early README dataset/results numbers are historical and superseded, not current evidence.
