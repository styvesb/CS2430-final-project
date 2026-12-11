# MoE-Infinity-style baseline (request-level EAM matching), validation split

Date: 2026-12-10. CPU only. Code `baselines/moeinf/`, tests `tests/test_moeinf_baseline.py` (6 pass, incl.
equivalence with line-by-line ports of the released `find_most_similar` / `predict`).
Outputs: `experiments/moeinf_validation_v1/` (+ `.log`). 5,409 validation passes, 75 requests.

Source: Xue et al., arXiv 2401.14361 (Sec. 4.3-4.5) and the released code
(github.com/EfficientMoE/MoE-Infinity `moe_infinity/memory/expert_tracer.py`, `expert_predictor.py`).
Applicability: routing-count history only, batch size 1, no trained part, no hidden states -> fits our setting.

## What is implemented
Request-level expert-activation matrix (EAM, layers x experts, routed-token counts) accumulated over the
request's earlier passes; top-1 cosine match (per-layer-normalised, mean over compared layers) against the
EAMs of all 1,463 training requests; score = matched counts x (1 - (l - anchor)/(L+1)).
Two views: `moeinf` = one match before the pass; `moeinf_layer` = also re-matched after every layer, as the
released code does.

Findings about the original worth stating: in the code, layers already observed in the current pass are
masked out of the comparison, and the query's other layers hold only history, so in-pass routing never changes
the match (offline R@8 at horizons 1-6: 0.2677-0.2680 vs 0.2668 at pass start; unit-tested).
The paper text describes matching the partial EAM; we follow the code.

## Adaptations (state with any result)
- Pass-start prediction (anchor -1) added; the original's first prediction follows layer 0.
- First pass of a request has no history (75 of 5,409 passes): training layer prior used instead.
- EAMC = fixed set of training requests (original: bounded, updated online); history counts retained passes only,
  including rejected candidates; no prefill.
- Shared scheduler/eviction/lookahead (4) for every policy, not MoE-Infinity's own eviction or unbounded queue.
- Latency is the fitted midterm cost model; 256 slots use coefficients extrapolated from the 64-slot fit.

## Prediction (layers 0-47)
| Predictor | R@8 | R@16 | Occ@8 |
|---|---:|---:|---:|
| Previous pass | 0.317 | 0.501 | 0.401 |
| MoE-Infinity-style | 0.267 | 0.443 | 0.337 |
| Ridge (ours; reproduces recorded 0.4346) | 0.435 | 0.702 | 0.525 |

## Replay: modeled time relative to demand (below 1 beats demand)
| Policy | 8 slots | 64 slots | 256 slots* |
|---|---:|---:|---:|
| Oracle | 1.030 | 0.927 | 0.853 |
| Ridge (ours) | 1.153 | 0.983 | 0.912 |
| Previous pass | 1.203 | 1.103 | 0.980 |
| MoE-Infinity-style, pass start | 1.254 | 1.153 | 1.076 |
| MoE-Infinity-style, re-matched per layer | 1.254 | 1.181 | 1.110 |

Misses avoided per prefetch at 64 / 256 slots (break-even 0.88): MoE-Infinity-style 0.56 / 0.69, Ridge 0.92 / 1.11.
The Oracle/Ridge/previous-pass rows reproduce `spice_3_comparison.md`.

## Reading
Request-level history identifies the workload cohort, not the next pass: it is less accurate than simply reusing the
previous pass, and it loses to demand loading at every capacity tested. Per-layer re-matching adds prefetches without
adding information. Valid as a baseline for batch-1 decode with a draft-time signal available; not a statement about
MoE-Infinity's own eviction/queueing, which was not reproduced.
