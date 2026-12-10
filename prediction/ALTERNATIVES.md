# Part II predictor experiments

Run from the repository root using `.venv`. This workflow trains small offline
predictors on existing traces; it never loads the target LM or changes vLLM.

```bash
.venv/bin/python -m unittest tests.test_alternative_predictors -v
.venv/bin/python -m prediction.run_alternatives \
  --output experiments/alternative_predictors_20261128_v1
.venv/bin/python -m prediction.audit_alternatives \
  --output experiments/alternative_predictors_20261128_v1
.venv/bin/python -m prediction.benchmark_alternative_graphs \
  --output experiments/alternative_predictors_20261128_v1
```

To resume, pass the same arguments and `--resume`. Completed models are reused;
an interrupted model restarts from its deterministic initialization. Resume
refuses changed code, dataset identity, or configuration. Use a new output path
to change hyperparameters. `--only p1_r96_bce --epochs 1` performs a smoke run
without test-set evaluation or final selection.

The suite includes P1 ranks 48/96/192, BCE versus BCE/ranking controls, a full
linear control, P2 residual versus shallow MLP controls, P3 router ranks 32/64
and a trainable-basis control, P4 common/grouped/per-layer adapters, P6 early
and late attention, P9 train-only PCA/prototypes, and P10 direct union versus
flattened rank/MLP heads. All training rows and split assignments are shared.

**Two different tasks:** stored `routing[:,1:3]` supplies native top-eight token
labels aligned with `X[:,0:2]`. Stored `Y` is the union of **three** verifier
positions, including the seed. Existing Ridge/MLP baselines predict this union
from **both** draft states. Their historical 43% is union recall, not token
Recall@8. Token heads' product-of-complements union scores are a diagnostic;
they do not explicitly model seed demand. No test labels choose architectures,
epochs, ranks, or temperatures. The two task winners are frozen before test
evaluation; test performance never changes the selection.

The output directory contains source snapshots, dataset/source hashes,
configuration, per-epoch validation curves, reload-checked best checkpoints,
per-layer/position metrics, baseline reproduction, frozen selection, held-out
results, isolated CUDA timings, `comparison.csv`, and `report.md`. FP32 is used
for training. Parameter-based BF16 sizes exclude working memory. Timings include
normalization and top-k and report the first candidate separately from both
candidates. They do not establish live transfer readiness or end-to-end speedup.
The post-run audit adds paired request-bootstrap intervals, selected models'
BF16 validation checks, and standalone PNG/PDF comparison figures.
The graph benchmark adds replay timings with deterministic ranking and checks
that every captured output exactly matches its eager counterpart. Graph setup,
input staging, target contention, and expert transfers are excluded.

Only the 48 small native router matrices are read from local safetensors to
construct P3. No expert weights are loaded. P3 includes an equivalent folded
readout and checks its predictions against the factored implementation.

P5 committed-route recurrence needs an audited committed-input stream; explicit
acceptance tags are absent from this merged dataset. Previous-pass unions include
rejected candidates and are not committed history. Reconstructing commits from
raw traces must independently validate actual input IDs, position advances, and
terminal requests. Candidate IDs for P7 can also be recovered from raw archives;
seed/confidence taps and D2/D3 supervision are absent from the merged dataset.
P8 remains an optional offline teacher after
the low-cost models establish useful baselines. These missing-data experiments
are explicitly deferred, rather than trained using future verifier information.

Load an artifact independently of the target LM:

```python
import torch
from prediction.load_alternative import DraftPredictor

predictor = DraftPredictor(
    'experiments/alternative_predictors_20261128_v1/p1_r96_rankloss/result.json',
    device='cuda',
)
with torch.inference_mode():
    logits = predictor(raw_draft_states)  # [B,J,2048], checkpoint's exact tap
    experts = torch.argsort(logits, dim=-1, descending=True, stable=True)[..., :8]
```

P1/P2/P3/P4/P9 can issue a first prediction after draft step one. P6 supports
one-position early inference and a different, two-position late refinement.
Direct union heads require both states. Prefetch integration must preserve native
routing, exact verification, completion-safe cache publication, and slot lifetime.
This study does not alter the live runtime.
