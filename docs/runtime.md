# Verify-Pass Residency runtime

How to use and reproduce the expert-residency runtime in `residency/` and the patched
vLLM in `runtime/vllm` (patches in `patches/cpu_expert_loading/`). The runtime keeps
a bounded pool of GPU expert slots, loads missing experts on demand, and can prefetch
experts ranked by a predictor of the next verification pass. Validated results are in
`reports/midterm/` and `docs/results/`;
the milestone-by-milestone development log that used to live here is in git history
(before this cleanup) and in `docs/` (C4E/C4F, Oracle-K8, Belady reports).

## Run the correctness example

```bash
.venv/bin/python -m unittest discover -s tests -p test_residency.py -v
.venv/bin/python -m residency.smoke
```

The example uses deterministic synthetic CPU tensors and synthetic scores over
three passes, including a demand-only pass. It executes every selected expert
and checks exact equality against fully resident execution using the same
PyTorch kernel. These are correctness fixtures, not experimental measurements.

## Cache and policy

`TorchExpertStore(weights, budget_bytes, device='cuda')` accepts immutable CPU
weights keyed by `(layer_id, expert_id)`. Each value is a tuple of tensors with
the same shapes/dtypes across experts. It preserves pinned CPU storage and pins
pageable inputs once. Device buffers are allocated once; transfers use blocking
`copy_`, and device synchronization fences consumers before slot reuse. There
are no dummy weights or hidden full-layer GPU weight copies in this component.

The budget covers the allocated expert tensor payload, rounded down to whole
slots. CUDA allocator overhead, activations, KV cache, attention weights, kernel
workspaces, and CPU weights require separate memory headroom. Existing full GPU
expert tensors must be removed by the eventual runtime loader; constructing this
cache beside those tensors does not implement model offloading.

`ResidencyScheduler` defaults to 48 layers, 128 experts, four-layer lookahead,
and eight predicted candidates per layer. Candidates are chosen by score within
each layer, with residency breaking ties. Scores are not probabilities and are
not compared across layers. Admission is deadline-first. Predictions only evict
unprotected lower-value entries; demand may evict protected entries. Current
execution groups are locked against eviction. Expired predictions lose future
value, with LRU breaking eviction ties. Missing scores mean demand-only operation.

```python
store = TorchExpertStore(cpu_weights, budget_bytes, device='cuda')
cache = ExpertCache(store)
scheduler = ResidencyScheduler(cache, lookahead=4, predicted_per_layer=8)
scheduler.begin_pass(scores)  # (48,128), or None for prefill/missing prediction
for layer in range(48):
    scheduler.prepare_layer(layer)
    mapping = scheduler.ensure_experts(layer, actual_ids)
    # Execute the original routing weights using mapping[expert_id] slot IDs.
    scheduler.finish_layer(layer)  # fences execution, releases, advances
scheduler.end_pass()
```

Use `execute_routed` to handle a layer whose union of requested experts exceeds
capacity. It groups contiguous tokens, preserving each token's complete expert
list and routing weights. At least eight slots are necessary for Qwen top-8;
smaller capacities fail explicitly before execution. For a three-position
verification, 24 slots suffice to hold the largest possible union without
chunking. Token chunking can change GPU GEMM selection and floating-point
rounding; end-to-end equivalence remains a required GPU check. Exceptions during
execution abort pass metadata and retain valid cached entries. Manual callers
must call `abort_pass()` if a pass fails or is cancelled.

## Predictor boundary

`DraftRidgePredictor(scaler, ridge)` wraps existing fitted objects. Input is two
ordered draft hidden vectors `(2,2048)`, with float16 dataset rounding followed by
float32 flattening/standardization, exactly as in `build_dataset_v2.py` and
`prediction/export_draft_ridge.py`. Output row `layer`, column `expert` comes from flat output
`layer * 128 + expert`. There is no target-routing input.

`PredictionMailbox` computes scores at proposal completion, consumes them once
at verification start, and discards mismatched identities. The worker must supply
an identity containing request ID and a unique proposal ID. Request resets,
cancellation, prefill and dummy/profile runs must discard pending proposals.
A file trace counter alone is not a reliable live proposal identity.

## Exported selected Ridge predictor

The selected configuration is now reproducibly exported, without tuning:
`alpha=10000`, `solver='cholesky'`, float32 inputs/labels, fitted training-only
`StandardScaler`, 4096 inputs and 6144 outputs.

Artifact (ignored, not committed):
`experiments/residency_ridge_alpha10000_v1/draft_ridge.npz` (~90 MiB compressed).
Validation/provenance report: same directory, `validation.json`.
Artifact SHA-256:
`3460810461d1735699587dd99794a2c5b16abbae7550c4beaf3a04bce955d2c4`.
The NPZ includes coefficients, intercept, scaler mean/scale/variance, scaler
sample count, configuration, feature/output indexing, dataset/workload hashes,
training/validation prompt IDs, package versions, and exporter source hash.
No pickle is used.

Regenerate to a **new, unused output directory**:

```bash
.venv/bin/python -m prediction.export_draft_ridge \
  --dataset experiments/workload_v2_full_500/eagle3_expert_demand_v2.npz \
  --output-dir experiments/residency_ridge_alpha10000_regenerated
```

This is an explicitly authorized CPU fit, limited to four BLAS threads. The
frozen training split has 25,297 passes; validation has 5,409. The exporter
selects only training/validation feature and label rows. ZIP decompression may
traverse excluded bytes; test features/labels are never materialized, inspected,
fitted, or evaluated. Dataset files are opened read-only. Existing family-audit
warnings remain (public source families and multilingual template relationships);
the split methodology was not changed.

Validation reproduced recall@8 **42.6932854348%**, recall@16 **68.7397439563%**.
Exported and sklearn recall were identical. Maximum absolute score difference
was **7.152557373046875e-7** over validation; allclose used rtol=1e-4, atol=1e-5.
Previously reported rounded recall is checked within 0.01 percentage points.
A mismatch fails the command and retains the report without retuning.

Inference uses only NumPy, with no sklearn or training-module import:

```python
from residency import RidgeArtifact, DraftResidencyController

# Create once per worker, after constructing the scheduler.
controller = DraftResidencyController.from_artifact(
    scheduler, 'experiments/residency_ridge_alpha10000_v1/draft_ridge.npz')

# After both draft representations are available, before verification:
controller.proposal_complete((request_id, proposal_id), draft_hidden_2x2048)
controller.begin_verification((request_id, proposal_id))
# Execute all target MoE layers through execute_routed(...).
controller.end_verification()
```

Direct inference: `RidgeArtifact(path).predict(draft_hidden_2x2048)` returns
`(48,128)` scores. Keep that instance alive across passes. A missing or mismatched
proposal falls back to demand-only scheduling; request cancellation/reset uses
`controller.reset()`. The scheduler never loads model artifacts itself.

The fitted artifact can also drive the synthetic execution smoke:

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 .venv/bin/python -m residency.smoke \
  --artifact experiments/residency_ridge_alpha10000_v1/draft_ridge.npz
```

This was run over three passes, 48 layers, 128 experts, top-8 routing, and eight
CPU slots. It checked exact expert-output equality and the byte budget, using
real exported Ridge coefficients but synthetic draft features, routing, and
small expert tensors. It is not target-model inference or a GPU benchmark.


## Isolated environment and reproduction

The separate `.venv-residency` interpreter loads source from `runtime/vllm` via
a `.pth` file. It **reads** the existing `.venv` dependencies and uses symlinks to
its binary extensions at the matching upstream revision. No pip installation,
rebuild or binary modification occurred. This is an isolated source/interpreter
configuration with shared read-only dependencies, not an independent copy of all
packages. Preserve `.venv`; do not run pip upgrades against the shared dependency
set. Versions are frozen in `patches/cpu_expert_loading/packages.txt`.

On an equivalent host with that original environment and checkpoint, use fresh,
unused source/environment paths as follows (the existing paths are already set
up; do not rerun over them):

```bash
git clone --depth 1 --branch v0.32.0 https://github.com/vllm-project/vllm.git runtime/vllm
git -C runtime/vllm switch -c feature/cpu-backed-experts
.venv/bin/python scripts/setup_residency_env.py
git -C runtime/vllm am ../../patches/cpu_expert_loading/0001-cpu-backed-experts.patch
```

Run the actual block-loading test with a fresh output directory:

```bash
.venv-residency/bin/python -m residency.loading_correctness \
  --checkpoint models/qwen3-target \
  --output-dir experiments/cpu_backed_loading_new
```

The test enables/disables the flag itself and constructs the actual Qwen MoE
block under vLLM's single-GPU configuration. It runs `AutoWeightsLoader` and
vLLM's generic postprocessing driver, not a substitute checkpoint loader. It
does not construct the full 48-layer model, run a forward, or instantiate an
LLM engine. For other loading-only callers, set `VLLM_CPU_BACKED_EXPERTS=1`
before constructing the model with the supported configuration.

`experiments/cpu_expert_loading_provenance/` preserves the installed source SHA
inventory, its differences from upstream, and package versions. Existing trace
instrumentation was preserved in `.venv` and the recorded diff, but deliberately
not applied to the experimental upstream checkout. Installed Python source
hashes were checked unchanged after implementation. Returning to `.venv/bin/python`
restores the original runtime; no uninstall/reset is needed. The project and
vLLM histories each retain their original revisions and feature commits.

## Full-model smoke procedure

Run only with GPU-workload approval:

```bash
.venv-residency/bin/python -m residency.full_model_smoke \
  --output-dir experiments/live_full_model_new
```

This uses one short prompt, greedy decoding, two output tokens, max length 64,
BF16, eager execution, one request, no speculation or quantization, and an
eight-slot global expert budget. Worker diagnostics check CPU ownership of all
96 expert tensors, all 48 executed layers, one shared context, mandatory misses,
bounded slots, and completed pass metadata. Layer-execution and cache counters
include startup profiling as well as generation. There is no performance test.
A fully resident BF16 Qwen checkpoint is about 56.87 GiB before runtime overhead,
so it cannot fit on the 48 GiB L40S; the exact complete-block comparison is the
numerical reference. Full-model generation alone does not establish full-model
output equivalence.


