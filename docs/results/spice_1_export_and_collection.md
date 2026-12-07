# Stage 1: token export and hidden-state collection

Date: 2026-11-28. Instance: g6e.2xlarge (1× L40S 46 GB), launched from the shared
image `ami-064365bb6b792ea80`. Code at commit `136acb0`.

## 1a. Token export (CPU)

**Command:** `python -m baselines.spice.export_tokens` over both raw collections (`workload_v2_full_500` and `vpr_overnight_20261106/collection`).

| Result | Value |
|---|---|
| Dataset passes recovered | **114,172 / 114,172** (all 1,613 requests; none missing) |
| Split | train 103,388 · validation 5,409 · test 5,375 |
| Output | `experiments/spice_tokens_v1.npz`, 1.3 MB, SHA-256 `f23d7c69…046feb` |

**Checks that passed for every pass:**
- The raw routing equals the dataset's routing row.
- The pass starts at the accepted token of the final output.

**Problem found and fixed: recorded positions are not text positions.** The traces' `token_starts`, which are also the dataset's `target_positions`, follow vLLM's scheduling counter. After a rejected draft that counter runs ahead of the text.

Example: after a pass at position 20 with no draft accepted, the next pass is recorded at 23 but actually starts at 21.

This affected **71% of passes**. The export now recovers each pass's true position by replaying acceptance against the final output tokens. Recorded positions are kept only as lookup keys. Without the fix, SPICE would have seen wrong positions, and therefore wrong attention, for most passes.

Our VPR dataset uses these numbers only to match rows, so its results are unaffected.

## 1b. Hidden-state collection (GPU)

**Model copy.** The image's disk was restored lazily from a snapshot, so model reads ran at about 6–23 MB/s, roughly 200 s per layer. A fresh copy of the same revision (`Qwen/Qwen3-30B-A3B@ad44e777`) was downloaded to the local NVMe in 5 minutes. All 16 weight-file SHA-256 checksums, the index and the config match the image's copy.

**Command:** `python -m baselines.spice.collect_states` with defaults: bf16, seed 2430, 400 training requests.

| Result | Value |
|---|---|
| Requests | 550: all 75 validation, all 75 test, 400 sampled training |
| Passes | 39,149 |
| Run time | **7 min** (4–6 s per layer) |
| Output | `experiments/spice_states_v1/`, 36 GB |

**Agreement with vLLM's recorded routing** (our recomputed top-8 vs. recorded top-8, per token and layer):

| | Mean | Lowest layer | Highest layer |
|---|---:|---:|---:|
| Share of the 8 experts that match | **0.981** | 0.973 | 0.995 |
| Tokens with all 8 matching | 0.856 | 0.802 | 0.957 |

Agreement declines slightly with depth: bf16 rounding differences accumulate and flip near-ties. This is good enough for training targets. SPICE is still scored against vLLM's recorded routing, so the mismatch can only hurt it, not help it.

**Data note:** a trial on 2 requests per split was stopped after 4 layers (overlap 0.988–0.995) to save time. The full run reports the same check for every layer.
