# Verify-Pass Residency prototype

Status: CPU-tested cache, scheduler, routed execution adapter, and predictor
handoff, plus isolated real-weight GPU execution. This is **not yet an enabled
vLLM worker integration**. Real checkpoint expert execution through the cache
is validated below; full-model output equivalence has not been tested.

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
`train_linear.py`. Output row `layer`, column `expert` comes from flat output
`layer * 128 + expert`. There is no target-routing input.

`PredictionMailbox` computes scores at proposal completion, consumes them once
at verification start, and discards mismatched identities. The worker must supply
an identity containing request ID and a unique proposal ID. Request resets,
cancellation, prefill and dummy/profile runs must discard pending proposals.
A file trace counter alone is not a reliable live proposal identity.

## Runtime inspection and remaining integration

The installed vLLM reports version 0.32.0, abbreviated build commit
`g5df63a720`; a full upstream commit has **not** been resolved. Project starting
commit: `bd940f3644e86010f9c0aefcc6a6849907249a14` (initial working tree clean).
No vLLM files or installed packages were changed for this prototype.

Inspected runtime boundaries:

- `model_executor/offloader/uva.py`: pinned CPU parameter storage and UVA views,
  or whole-module parameter materialization. No individual-expert slot map.
- `model_executor/offloader/prefetch.py`: whole-parameter/module buffer pools.
- `model_executor/models/qwen3_moe.py`: gate and fused experts selected through
  `FusedMoEFactory`.
- `layers/fused_moe/unquantized_fused_moe_method.py`: `apply` receives original
  top-k IDs/weights; `_setup_kernel` can repack weights for a backend.
- `layers/fused_moe/fused_moe.py`: canonical unquantized Triton `fused_experts`
  accepts stacked weights and top-k IDs. `vllm_unquantized_kernel` exposes this
  boundary, with slot-remapped IDs and no router changes.
- Existing speculator instrumentation captures hidden vectors and writes NPZs;
  it does not publish a prediction to the next target forward.

Practical next implementation: eager-only, batch-one, single-GPU, canonical
unquantized SiLU experts. Retain CPU weights at loading time before backend
repacking; pass the original router's top-k outputs through `execute_routed`;
connect proposal completion/verification start/end to the mailbox and scheduler.
Disable compilation/CUDA graphs, expert parallelism, quantization and conflicting
parameter offload hooks for this path. Prefill must use demand fallback too.
The current adapter is not automatically installed into `LLM(...)`.

Before modifying vLLM, create a dedicated source checkout and feature branch,
resolve and record the full upstream base commit, inventory existing installed
instrumentation, and preserve its diff separately. Reapply reviewed changes only
in that checkout. Use a separate virtual environment with pinned package/build
versions; retain `.venv` intact. Do not run the historical
`patch_draft_capture.py` helper against site-packages. Any eventual source changes
must be committed/exported as patches with a change log. Do not assume existing
trace patches cover every installed instrumentation difference.

## Restore and validation boundary

All changes in this task are project source additions/docs and separate Git
commits. The previous project remains available at the starting commit; use
`git worktree add <new-unused-path> bd940f3644e86010f9c0aefcc6a6849907249a14`
to inspect/run it without deleting current work. No reset, clean, or environment
rollback is required. Generated predictor artifacts belong under ignored
`experiments/` and must not be committed.

GPU smoke proposal (requires explicit approval under AGENTS.md): tiny real-weight
copy/kernel equivalence first, then one short EAGLE-3 request with baseline versus
cache. Expected outputs: equality/tolerance checks and correct request/pass
alignment, not performance measurements. Full-model runtime/cost depends on the
isolated build and load path; allow roughly 10–30 minutes of an already running
L40S instance after setup (cost = elapsed hours × your EC2 hourly rate). This run
has not been launched, and runtime hooks must exist before it is useful.

## Exported selected Ridge predictor

The selected configuration is now reproducibly exported, without tuning:
`alpha=10000`, `solver='cholesky'`, float32 inputs/labels, fitted training-only
`StandardScaler`, 4096 inputs and 6144 outputs. This follows the draft branch of
`benchmark_ridge_inference.py`; the older `train_linear.py` still specifies
alpha=100 and was deliberately left unchanged.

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
.venv/bin/python export_draft_ridge.py \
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


## Real Qwen3 expert GPU correctness milestone

Reproduce on the existing GPU host (no installation/build/download required):

```bash
.venv/bin/python -m residency.gpu_correctness \
  --checkpoint models/qwen3-target \
  --output-dir experiments/gpu_expert_correctness_new_run
.venv/bin/python -m unittest discover -s tests -p test_gpu_checkpoint_layout.py -v
```

Use a new output directory; existing results are never overwritten. GPU execution
requires authorization under AGENTS.md; this isolated test was explicitly
requested and run. It creates no model instance and reads only 16 experts from
layer 0 through safetensors on CPU. Original checkpoint expert IDs 0–15 remain
unchanged. The scheduler uses `layers=1, experts=16` to describe that real subset;
no fabricated experts or model weights fill the rest of the model.

Checkpoint layout: BF16 `gate_proj` and `up_proj` are each `[768,2048]`;
`down_proj` is `[2048,768]`. Canonical unquantized Triton SiLU weights are
`w13 = cat([gate_proj, up_proj], dim=0)` of shape `[1536,2048]` and unchanged
`w2 = down_proj`. Stack along expert/slot dimension, without transpose, shuffle,
quantization or backend-specific repacking. This matches the vLLM routed-expert
loader's w1/w3 half ordering. The direct Triton `fused_experts` entry point accepts
these tensors, unlike arbitrary backend-repacked `RoutedExperts` parameters.

The fully resident reference has all 16 experts on the GPU. The cached path uses
unchanged `TorchExpertStore`, `ExpertCache`, `ResidencyScheduler`, `execute_routed`
and `vllm_unquantized_kernel` with eight slots. Each expert occupies 9,437,184
bytes; cache expert tensors occupy exactly 75,497,472 bytes (72 MiB), excluding
kernel/allocator overhead. CPU sources are pinned. Blocking transfers and device
fences precede execution and slot reuse. Both paths use identical BF16 hidden
inputs, float32 normalized routing weights and original top-8 decisions.
Assertions verify original-to-slot ID mapping, unchanged routing weights,
resident slot contents, stable buffer pointers and capacity after every pass.

Executed on NVIDIA L40S with existing vLLM 0.32.0 / PyTorch 2.13.0, seed 2430.
Results are in ignored `experiments/gpu_expert_correctness_v1/results.json`,
including per-tensor source SHA-256 hashes and per-case error/counter records.

| Case | Tokens / expert union | Demand hits / misses | Evictions | Max abs / relative error | Exact |
|---|---:|---:|---:|---:|---|
| Cold demand, incorrect prediction | 1 / 8 | 0 / 8 | 8 | 0 / 0 | yes |
| Repeated resident demand | 1 / 8 | 8 / 0 | 0 | 0 / 0 | yes |
| Overlapping selections | 3 / 10 | 12 / 12 | 20 | 0 / 0 | yes |
| Disjoint selections | 2 / 16 | 8 / 8 | 8 | 0 / 0 | yes |
| Consecutive pass, incorrect prediction | 1 / 8 | 0 / 8 | 8 | 0 / 0 | yes |

All five sequential passes passed. Predictions deliberately rank experts 8–15
above requested experts 0–7 in the incorrect-prediction cases. Speculative loads
are included in load/eviction counters, but demand hits/misses count only demand.
The overlapping and disjoint unions exceed eight slots and exercise token
grouping. Every case was bit-identical, including different reference/cache
expert counts and chunked execution. The test additionally checks allclose at
`rtol=0.016, atol=0.002` (approximately two BF16 eps relative); relative errors
use `max(abs(reference), 1e-8)` as denominator. Exact equality is reported
separately rather than assumed for all future GPUs/kernel configurations.

vLLM warned that optional FlashInfer kernels and tuned L40S MoE configurations
were unavailable. Its existing default Triton configurations worked; no packages
or kernel bundles were installed. No adapter or vLLM source changes were needed.
This establishes isolated real-expert cache correctness, not full-model
numerical equivalence, latency improvement, or live speculative integration.
The remaining worker blockers are CPU weight ownership before backend repacking,
proposal-identity handoff, target-pass lifecycle hooks, and eager-only loading
without retaining full GPU expert parameters. Those changes are outside this
milestone and still require a separate tracked vLLM checkout.
