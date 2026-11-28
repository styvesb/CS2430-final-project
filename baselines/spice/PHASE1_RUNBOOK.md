# SPICE Phase 1–2 runbook (for the collection instance)

Builds a real SPICE baseline on our exact verification passes: export token IDs,
collect target hidden states, train the SPICE draft, write its predictions.
Everything is resumable, refuses to overwrite finished outputs, and was tested
end to end on a tiny random Qwen3-MoE (`tests/test_spice_phase1.py`). It has
**not** yet run on the real model, so do step 3's quick check first.

Run from the repo root on the instance, with the project venv active and **no
vLLM job using the GPU**. Paths below assume the repo is `~/cs2430-project`;
adjust if not.

```bash
git fetch && git checkout feature/verify-pass-residency && git pull
source .venv/bin/activate
python -c "import torch, safetensors, numpy; print(torch.__version__, torch.cuda.is_available())"
D=experiments/vpr_merged_20261106_v1/eagle3_expert_demand_v3.npz
M=models/qwen3-target          # directory with config.json and *.safetensors
```

## 0. Tests (CPU, ~3 min)
```bash
python -m unittest discover -s tests -p 'test_spice_*.py'
```
Expect `OK` (Phase 1 tests are skipped if `transformers` is missing).

## 1. Export token IDs (CPU, minutes, a few MB)
```bash
python -m baselines.spice.export_tokens --dataset $D \
    --collections ~/cs2430-project/experiments/workload_v2_full_500 \
    --output experiments/spice_tokens_v1.npz --allow-missing
```
It checks every pass's raw routing against the dataset and every rebuilt
sequence against `result.json`. Only the original 500-request run's raw traces
are kept on the instance; it holds all 75 validation and 75 test requests and
350 training requests. Expect `rows` = 36081, splits train 25297 / validation
5409 / test 5375, and 1113 missing requests (the training-only extension run,
whose raw traces were not kept).

## 2. Plan the collection (CPU, seconds)
```bash
python -m baselines.spice.collect_states --model-dir $M --dataset $D \
    --tokens experiments/spice_tokens_v1.npz --output experiments/spice_states_v1 --plan-only
```
Selection: all 75 validation and 75 test requests plus up to 400 training
requests (seed 2430), so all 350 available ones. Expect 36,081 passes and
**~35 GB** of output; check `df -h` has room.

## 3. Quick check on the real model (GPU, a few minutes)
```bash
python -m baselines.spice.collect_states --model-dir $M --dataset $D \
    --tokens experiments/spice_tokens_v1.npz --output experiments/spice_states_check \
    --limit-requests 2
```
Each layer prints `routing exact-set` and `overlap`: how often our recomputed
top-8 equals the routing vLLM recorded. Expect overlap close to 1 (bf16
kernels differ, so a few near-ties flip). **If overlap is below ~0.9, stop and
send `experiments/spice_states_check/routing_check.json`.** Delete
`spice_states_check` afterwards.

## 4. Full collection (GPU, estimated 30–60 min; ~1.5 GB GPU memory)
```bash
python -m baselines.spice.collect_states --model-dir $M --dataset $D \
    --tokens experiments/spice_tokens_v1.npz --output experiments/spice_states_v1
```
Mostly disk-bound: it reads the 61 GB checkpoint once (one layer at a time)
and writes about 40 GB. If interrupted, rerun the same command; it resumes at
the last finished layer.

## 5. Train the SPICE draft (GPU; time it from the first log line)
```bash
python -m baselines.spice.train --states experiments/spice_states_v1 --model-dir $M \
    --output experiments/spice_draft_v1
```
20,000 steps by default, with a validation line every 1,000 steps (Recall@8 per
horizon). If the first 1,000 steps take more than about 10 minutes, tell us
before letting it run. Rerunning the command resumes.

## 6. Validation predictions (GPU, minutes; ~390 MB)
```bash
python -m baselines.spice.predict --states experiments/spice_states_v1 --model-dir $M \
    --checkpoint experiments/spice_draft_v1/best.pt --split validation \
    --output experiments/spice_predictions_validation_v1.npz
```
Do **not** run `--split test` yet; the test split is used once, after every
choice is frozen.

## What to send back
| File | Size | Why |
|---|---|---|
| `experiments/spice_tokens_v1.npz` | MBs | Lets us rerun everything else elsewhere |
| `experiments/spice_states_v1/{plan,routing_check,complete}.json` | KBs | Collection provenance and routing agreement |
| `experiments/spice_draft_v1/{config,history}.json` and `best.pt` | ~800 MB | Training record and trained draft |
| `experiments/spice_predictions_validation_v1.npz` | ~390 MB | Input to `evaluate.py --spice-predictions` |

Keep `experiments/spice_states_v1/` (~35 GB) on the instance; it is needed for
retraining and the test-split predictions.
