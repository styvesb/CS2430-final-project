# SPICE-style baseline (reimplementation)

Compares our **draft-side, whole-pass** expert prediction (EAGLE-3 draft states →
all 48 layers of the next verification pass) with **SPICE-style target-side,
layer-ahead** prediction (routing at layer *a* → layers *a+1 … a+l_max*, confidence-
adaptive depth), on our model, data, scheduler and cost model.

This is **not** the SPICE authors' code. Their anonymous release
(`anonymous.4open.science/r/SPICE`) has no license, runs its predictor against a
synthetic 8-layer/16-expert target, and reports simulated latency from fixed
constants, so we reimplement the method rather than port the code. Name results
"SPICE-style (exact mode, reimplemented)", not "SPICE".

## Phase 0 (this directory, CPU only)

Results and findings: [PHASE0_REPORT.md](PHASE0_REPORT.md).

| SPICE component | Here | Status |
|---|---|---|
| Anchor on the target's current layer | Anchor on layer *a*'s routed experts (all 3 positions; known before layer *a*'s experts run) | Routing only; no hidden states yet |
| Routing-history context → logits (linear) | `Transition`: per-(a, h) ridge map, 8-hot set at *a* → presence at *a+h* | Same-token, closed form from training co-occurrence |
| Code baseline `anchor_repeat` | `AnchorRepeat` | Faithful |
| Code baseline `layer_prior` | `LayerPrior` (also SPICE's pass-start fallback) | Faithful |
| Adaptive depth: stop once depth ≥ l_min and confidence < τ | `adaptive_depth`, defaults l_min=2, l_max=6, τ=0.7 (their defaults) | Confidence = top-8 presence mass / 8 |
| Frozen target attention/routers + LoRE surrogate rollout | — | Phase 2 (needs per-layer router inputs) |
| Surrogate substitution / CPU execution of misses | — | **Excluded**: lossy or needs a CPU expert path; baseline is exact mode |
| Their cache/latency simulator | Live `ResidencyScheduler` + `ExpertCache` replayed on CPU tensors | Same admission/eviction/grouping as the live system |

Other comparators: `demand` (no prediction), `prior`, `previous_pass` (same
layer of the previous pass: the recency baseline missing from the midterm),
`ridge`/`mlp` (our frozen 1,463-request heads), `oracle` (ground-truth top-8),
`mlp+transition` (draft scores at pass start, target-side rows replace them
inside the confident horizon).

### Fairness rules
- Fitting uses the training split only; choose everything on validation and run
  `--split test` once at the end.
- All policies share the scheduler (K=8, lookahead 4, deadline-then-score
  admission, expert-ID ties), capacity and cost model.
- Target-side predictors anchor only on layers that have already been routed
  (unit-tested: the scheduler refuses updates to the current or earlier layers).
- Equal memory: routing-only predictors here are a few MB on the CPU, so no slot
  reduction is needed. Phase 2's surrogate experts (~400 MB BF16 at rank 16)
  must be charged against the slot budget.

### Approximations (state them with any result)
- **Latency is modeled, not measured**: `model_ms = 0.709 ms × mandatory loads +
  0.629 ms × speculative loads` (midterm fit; 8-slot coefficients at S=8). At
  other capacities the 64-slot fit is extrapolated and flagged in the output.
- No prefill passes; the cache starts cold at each request and at each missing
  verification pass; no copy/compute overlap, FIFO queueing or predictor
  compute time. Target-side prediction would cost GPU time per layer in a live
  system; the draft heads cost 0.26–2.5 ms per pass on the CPU.
- The live scheduler's victim search is O(S) per eviction, so simulation (and a
  live run) slows down sharply at large S: about 0.3–0.5 s per pass at S=1024.

## Run (on the instance; CPU only, no model or GPU)

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_spice_baselines.py' -v   # ~2.5 min
OPENBLAS_NUM_THREADS=4 .venv/bin/python -m baselines.spice.evaluate \
    --output experiments/spice_phase0_validation_v1 --capacities 8,64,256
```

Cost on validation (75 requests, 5,409 passes): the default run took 68
minutes with 6 workers on an Apple-silicon laptop (prediction metrics a few
minutes; residency 1.5–8 minutes per policy and capacity, slowest at S=256).
`--capacities 1024` would take several hours. Comma lists for `--tau`,
`--l-min` and `--layer-update replace,union` sweep the layer-ahead policies
(the 18-setting sweep at 64 and 256 slots took about 2 hours with 6 workers). `--limit-requests N` gives a
quick subset. Pass `--dataset` if the merged dataset lives elsewhere. The script refuses to overwrite an output directory and
aborts if the Ridge head's validation Recall@8 does not reproduce the scaling
study (0.4346).

Outputs: `config.json` (arguments, dataset and checkpoint hashes, commit),
`prediction.{json,csv}` (Recall@8/16 and occurrence@8; all layers and layers
`l_max`–47 for like-for-like horizons), `residency.{json,csv}` (loads, hits,
prefetch use, misses avoided per prefetch vs the 0.88 break-even, modeled time
vs demand), `complete.json`.

## Later phases (need approval for GPU work)
1. **Collection**: save each layer's router input for ~20K passes (~0.56 MiB per
   pass in FP16, ~11 GiB), split-preserving.
2. **SPICE predictor**: frozen target routers + rank-16 LoRE surrogates +
   routing-history context, route-KL + alignment losses, adaptive depth. Real
   target attention needs the KV cache; start with a residual-plus-router rollout
   and document it.
3. **Live (optional)**: per-layer score updates in the runtime's prediction
   handoff; only if Phase 2 wins offline.
