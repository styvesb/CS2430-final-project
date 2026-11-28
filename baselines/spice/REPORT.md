# SPICE baseline: status report

## Goal

Compare our approach (Verify-Pass Residency, VPR) with SPICE on the same
model, data, cache and cost model, so the remaining differences come from the
prediction method.

| | VPR (ours) | SPICE |
|---|---|---|
| When it predicts | Before a verification pass starts | During the pass, at every layer |
| Input | The EAGLE-3 draft's hidden states | The target model's own hidden state at the current layer |
| Output | Expert scores for all 48 layers of the pass | Expert scores for the next 1–6 layers |
| Predictor | Small trained head (Ridge or MLP) | A cheap copy of the next layers: the target's real attention and routers, with small low-rank stand-ins ("LoRE") for the 128 experts per layer |
| Lead time for loading | Up to a whole pass | One to a few layers |

## What is shared with our setup

Every comparison uses:
- **Model and hardware assumptions:** Qwen3-30B-A3B (48 layers, 128 experts per layer, 8 used per token); verification passes of 3 tokens.
- **Data:** our merged EAGLE-3 dataset and its train/validation/test split (by prompt and topic family). Fitting uses training data only, settings are chosen on validation, and test is run once at the end.
- **Cache and scheduler:** our actual `ResidencyScheduler` and `ExpertCache` code, run over recorded routing with placeholder tensors. Same rules for every method: 8 experts protected per layer, 4-layer lookahead, same eviction. A unit test confirms the replay gives exactly the same load counts as the live execution path.
- **Cost model:** the midterm fit, about 0.71 ms per demand load and 0.63 ms per prefetch. Latency is modeled from load counts, not measured.
- **Metrics:**
  - Recall@8: the fraction of needed experts that are in the predicted top 8.
  - Loads per pass, and the fraction of prefetches that are actually used.
  - Misses avoided per prefetch: a prefetch pays for itself above 0.88.
  - Modeled transfer time relative to loading on demand only.
- **Memory:** SPICE's stand-in experts (~400 MB, about 42 expert slots) are charged against the cache budget.

## Built so far

### Phase 0: done (CPU, results in [PHASE0_REPORT.md](PHASE0_REPORT.md))

A simplified SPICE that predicts later layers from which experts the current
layer picked, without hidden states. It is a lower bound for SPICE. It was
compared against loading on demand, the previous pass's experts, our Ridge and
MLP heads, and a perfect-knowledge oracle, and tuned over 18 settings.

| Modeled time vs. demand loading | 64 slots | 256 slots |
|---|---:|---:|
| Ridge (ours) | **0.983** | **0.912** |
| Simplified SPICE, best setting | 1.060 | 1.054 |
| Oracle (perfect top 8) | 0.927 | 0.853 |

Our heads are more accurate (Recall@8 0.44 vs 0.38–0.41) and are the only
predictors that beat demand loading. Only 78% of the simplified SPICE's
prefetches get used, below the 88% needed to pay off. With much cheaper
prefetches (transfers overlapped with compute), its wider coverage would win.
That makes lead time the key open question.

### Phases 1–2: real SPICE, built and tested, not yet run on the real model

| Step | Script | Runs on |
|---|---|---|
| 1. Export each pass's exact input tokens (including rejected draft tokens) and its context from the raw traces | `export_tokens.py` | Teammate's instance, CPU |
| 2. Run the target over every pass and save its hidden state entering each layer, its router outputs, and the context's attention keys/values | `collect_states.py` | Teammate's GPU |
| 3. Train SPICE | `train.py` (`model.py`) | GPU |
| 4. Save SPICE's predictions for every pass and layer, plus its own compute time per layer | `predict.py` | GPU |
| 5. Add SPICE to the comparison | `evaluate.py --spice-predictions` | Laptop |

Instructions for the teammate: [PHASE1_RUNBOOK.md](PHASE1_RUNBOOK.md).

- **Collection is cheap.** It loads one layer of the model at a time (about 1.5 GB of GPU memory), so it doesn't need the full 61 GB model in memory or vLLM. Estimated 30–60 minutes and about 35 GB of output.
- **Training data.** Only the original 500-request run's raw traces were kept. They cover all 75 validation and 75 test requests and 350 training requests, so SPICE trains on 350 requests. For a fair comparison we also report our heads trained on the same 350 requests (the scaling study has them), alongside the full 1,463.

## How SPICE is reimplemented

Starting from the target's true hidden state at layer *a*, for each of the next layers:
1. Apply that layer's real attention, using the true context plus the pass's own predicted tokens.
2. Apply that layer's real router, plus a small learned correction from the experts chosen in earlier layers (a GRU over routing history).
3. Pick the top 8 experts and approximate their output with the low-rank stand-ins, giving the next layer's hidden state.
4. Stop predicting further ahead once confidence (the probability mass on the top 8) drops below a threshold, after a minimum depth.

Training loss: the gap between predicted and true routing probabilities (KL
divergence) plus 0.1 × the gap between predicted and true hidden states.
Prediction restarts from the true state at every layer.

**Differences from SPICE's released code** (their code only runs on a synthetic toy model):
- **Real attention.** Their toy attention looks at each token alone; ours uses the context, as a real model must.
- **Scale-adjusted hidden-state loss.** Qwen3's hidden states grow by orders of magnitude across layers, so the hidden-state gap is measured relative to the state's size. Their plain version is available as an option.
- **Different training data:** 350 training requests (see above).
- **Recomputed training targets.** The targets come from our own forward pass, not vLLM's. `routing_check.json` reports how often the two agree.

## What is tested

28 unit tests, all passing on the laptop. The SPICE pipeline tests use a tiny random Qwen3-MoE model.
- **Our Qwen3 implementation** matches Hugging Face's layer by layer, for both checkpoint formats.
- **The export** rebuilds every pass's tokens and context, and refuses mismatched routing, missing requests and overwrites.
- **Collected states and router outputs** match a direct Hugging Face run of each pass. An interrupted collection resumes to identical files.
- **SPICE's first step** reproduces the target's routing exactly when nothing is learned yet, which checks the attention-with-context code.
- **Training, resuming, prediction and the evaluation hookup** run end to end.
- **The replay simulator** matches live execution and its accounting is consistent; predictions only use information available at that layer.

## Not yet known

- **Agreement with vLLM's recorded routing** on the real model. A two-request check comes before the full run.
- **Training time and quality** on real data. The learning rate and step count are our choice, not taken from SPICE's training script.
- **Lead time.** A replay that times transfers against per-layer compute is not built yet (laptop work). It decides whether SPICE's one-to-few-layer lead can hide its loads.
- **Test-split results** come only after all settings are frozen on validation.
