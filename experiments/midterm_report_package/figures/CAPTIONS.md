# Figure captions and interpretation

- `new_system_latency_ratios`: geometric mean of ten matched prompt-median latency ratios (each median has three repetitions). Error bars are 95% percentile bootstrap intervals over prompts, 5,000 resamples, seed 2430. Both panels share a vertical scale. Reference one is demand. Smaller is better; these are latency ratios, not speedups. The fixed small workload limits generalization.
- `new_system_transfers`: arithmetic mean logical expert-load bytes per measured request divided by 2^30. Thirty requests per bar; repeated expert loads count repeatedly. No claim about physical PCIe bandwidth or all model traffic.
- `offline_scaling`: validation micro Recall@8 and routed-occurrence coverage@8 versus request count. Same fixed 75 validation requests, one training seed, nested train subsets. Truncated percentage axes display small absolute changes and must not be read as relative speedups.
- `layer_recall`: full-data validation micro Recall@8 within each of 48 MoE layers. Each model uses its saved best validation checkpoint. Layer differences are descriptive, without independent training-seed uncertainty.
- `ridge_alpha_search`: saved validation Recall@8 for every tested alpha and request count. Alpha multiplies L2 in an unnormalized sum-of-squares objective; curves connect discrete tested values and do not imply measurements between them. Test set was not used in this search.

PDF and PNG pairs represent the same plotted data. Numerical source tables and raw-source references are in tables/ and sources_manifest.md. Offline oracle occurrence coverage is a ranking upper bound; GPU oracle policies are information-aided runtime experiments subject to scheduler constraints.
