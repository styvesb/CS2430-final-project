# Verify-Pass Residency prototype

Status: live demand-only CPU-backed execution is validated, including a saved
full Qwen3 smoke generating `" Paris."` with one shared 72 MiB expert cache.
Six complete-block comparisons were bit-identical to resident vLLM. Full-model
numerical equivalence and performance improvements have not been established.
Earlier milestone sections below describe historical states; the latest verified
status and predictor integration proposal are recorded at the end.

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

## CPU-backed vLLM loading milestone

Implemented in `runtime/vllm`, branch `feature/cpu-backed-experts`, commit
`33eda19` on upstream `5df63a7203cdb9328d824a27b682e77c7b9928be` (v0.32.0).
The full upstream release revision is now resolved. Project starting revision
for this milestone was `5f0425a52b4d3e5b00a75b020c5532a13383053d`.
`patches/cpu_expert_loading/0001-cpu-backed-experts.patch` preserves the complete
source change independently of the ignored checkout; `manifest.json` records
revisions and artifact locations. The installed `.venv` remains unchanged.

### Loading path and ownership

Qwen's `AutoWeightsLoader` delegates routed expert shards to
`RoutedExperts.load_weights`, which maps original checkpoint expert IDs and
w1/w3/w2 projections into stacked gate/up and down parameters. `FusedMoEFactory`
constructs `RoutedExperts`; its quant-method selection precedes dimension
rounding and `create_weights`. The opt-in `CPUBackedMoEMethod` is selected there,
before any expert parameter allocation. It allocates the final BF16 canonical
CPU tensors directly with pinned memory, retaining the existing shard loader.
The original loader's successful loads are tracked per expert/projection;
postprocessing rejects missing projections.

Crucially, `requires_device_loading=False` prevents the generic post-load
`device_loading_context` from temporarily materializing the entire layer on GPU.
Postprocessing checks ownership/completeness without backend repacking. No
scheduler or predictor execution hooks were added. `apply` fails explicitly:
this is a loading interface, not an inference implementation.

Modified upstream files:

- `vllm/envs.py`: registers `VLLM_CPU_BACKED_EXPERTS`.
- `vllm/model_executor/layers/fused_moe/routed_experts.py`: opt-in method selection.
- `vllm/model_executor/layers/fused_moe/cpu_backed.py`: guards, pinned allocation,
  loading completeness, ownership checks and `expert_views(model)`.

`expert_views` returns borrowed immutable `(w13,w2)` views keyed by original
`(layer_id,expert_id)`. After normal post-load processing, create one shared pool:

```python
from residency.vllm_storage import create_expert_store
store = create_expert_store(loaded_model, budget_bytes=8 * 9437184)
# Existing ExpertCache(store) and execution adapter can consume this store later.
```

This allocates exactly the requested whole-slot GPU payload and rejects a second
store on the same model object. Views share pinned parameter storage; no full
host copy or full GPU copy is created. The model and store must remain alive,
CPU weights immutable, and weights must not be reloaded after cache creation.
Do not move the model with `.cuda()`/`.to()` after loading. The flag controls CPU
ownership; the explicit `budget_bytes` argument controls cache allocation.

Supported: canonical Qwen3-30B-A3B BF16, single CUDA GPU, one request, eager,
standard safetensors, auto/Triton backend selection. Quantization, EP/TP/PP/DP,
context parallelism, DBO, LoRA, speculation, graphs/compilation and parameter
UVA/prefetch offloading are rejected. Canonical non-transposed expert weights
and complete 128-expert layers are required. Unsupported layouts fail before
expert allocation. `VLLM_CPU_BACKED_EXPERTS=0` (default) selects the unchanged
original method. Shared experts and attention/non-expert loaders are untouched;
this Qwen checkpoint has no shared experts, so no shared-expert loading result
is claimed.

### Isolated environment and reproduction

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

### Measured correctness and allocation checks

Final successful report: `experiments/cpu_backed_loading_v4/results.json`.
NVIDIA L40S, actual layer 0, all 128 experts / 384 checkpoint projections:

| Check | Default loading | CPU-backed loading |
|---|---:|---:|
| Expert parameter ownership | CUDA | pinned CPU |
| Expert bytes on GPU after loading | 1,207,959,552 | 0 |
| Router bytes on GPU | 524,288 | 524,288 |
| Peak GPU allocation increase during construction/loading/postprocessing | 1,208,483,840 | 524,288 |
| Subsequent eight-slot pool allocation | not created | 75,497,472 |

All loaded CPU projections and the normal GPU router matched their checkpoint
values exactly. Sixteen expert transfers through eight slots matched their CPU
sources exactly, including eight evictions. Slot allocation was checked against
`torch.cuda.memory_allocated`, and peak GPU allocation verified that full expert
weights were never temporarily materialized during postprocessing. CPU view data
pointers confirmed no second pinned host allocation. Unsupported dtype, CPU
device, non-eager execution, multiple requests, TP and alternate-backend cases
were rejected. Existing 14 scheduler/cache CPU tests also passed.

An initial test stopped before weight loading due to distributed configuration
ordering. A second completed its assertions but hung in distributed teardown;
that task-owned process was terminated. The final test uses explicit teardown
and exited successfully. No results from failed/incomplete runs are substituted
for the final report.

The verification covers one real block using the actual vLLM loading path;
whole-model startup, attention loading and all 48 layers together were not
exercised. Next work is connecting the live expert computation to the shared
cache, replacing the intentional execution rejection, then integrating proposal
identities and pass lifecycle. Full-model inference remains unsupported here.

## Live demand-only cached execution

The loading-only rejection is replaced by live execution in vLLM commit
`b57c2b4`, following loading commit `33eda19` on the same feature branch.
The project milestone starts from `86da152`. Apply both exported patches in order
when reconstructing the isolated checkout:

```bash
git -C runtime/vllm am ../../patches/cpu_expert_loading/0002-live-cached-execution.patch
```

Execution path: Qwen block → MoERunner gate/router → original top-k selection →
`RoutedExperts.forward_modular` → `CPUBackedMoEMethod.apply` → project
`CachedExecution` → unchanged `execute_routed` and canonical Triton kernel.
Router IDs and weights are passed unchanged; only expert IDs passed to the
kernel are remapped to slots. CPU ownership, weight layout, pinned sources,
blocking transfers, and slot-reuse fences are preserved.

The post-load driver binds all loaded CPU-backed layers to **one global pool**,
`ExpertCache` and `ResidencyScheduler`. Set `VLLM_CPU_BACKED_EXPERTS=1` and,
optionally, `VLLM_CPU_EXPERT_CACHE_BYTES` (default `75497472`, eight slots).
Budgets smaller than eight complete experts fail. Whole-slot rounding is the
same as `TorchExpertStore`; activations, KV cache and workspaces are outside this
expert payload budget. The disabled flag selects the original method, does not
instantiate the project cache/scheduler, and passed the normal-forward reference.

`residency.vllm_storage` is the explicit cross-repository boundary: the project
must be importable in the isolated worker interpreter. It does not duplicate
cache or scheduling code inside vLLM. It uses demand-only scheduling with zero
predicted candidates. A model forward starts a pass at layer 0, advances through
contiguous layers, and ends at the last loaded MoE layer. Concurrent or out-of-order
forwards reject; execution errors abort metadata. This is single-request,
eager-only operation. There are no Ridge/EAGLE hooks or asynchronous transfers.
The earlier `create_expert_store` example is now handled automatically by the
post-load hook; callers must not create an additional store.

### Complete-block actual-forward validation

```bash
.venv-residency/bin/python -m residency.block_execution_correctness \
  --output-dir experiments/live_block_new
```

Successful report: `experiments/live_block_v2/results.json`. The test constructs
and loads the complete real layer-0 MoE block twice, with normal resident experts
and CPU-backed experts. Both execute the actual block forward, including its
real checkpoint router. Input rows are selected deterministically from a seeded
candidate pool to obtain genuine overlapping and disjoint top-8 decisions;
routing is never replaced or forced. Both paths use BF16 and the Triton backend.
The router's returned top-k IDs and float32 weights were checked exactly equal.

| Forward | Tokens | Actual expert union | Max absolute / relative difference | Exact |
|---|---:|---:|---:|---|
| Single token, cold demand | 1 | 8 | 0 / 0 | yes |
| Repeat, cache hit | 1 | 8 | 0 / 0 | yes |
| Overlapping selections | 2 | 15 | 0 / 0 | yes |
| Disjoint selections | 2 | 16 | 0 / 0 | yes |
| Consecutive different routing | 1 | 8 | 0 / 0 | yes |
| Consecutive return to original routing | 1 | 8 | 0 / 0 | yes |

Allclose uses rtol=0.016, atol=0.002; relative errors use a 1e-8 denominator
floor. Final cumulative demand counters: 26 hits, 38 misses, 30 evictions.
The eight GPU slot tensors occupy 75,497,472 bytes; full expert parameters stay
on CPU. Unions larger than the pool execute through the existing token-grouping
adapter. An initial reference attempt lacked vLLM's workspace-manager setup;
the final test initializes it explicitly and shuts down distributed resources.
The failed setup process was terminated after the corrected run passed.

All 78 CPU tests passed, including new shared-pool, multi-layer/multi-forward,
and failure-cleanup checks. The earlier loading test now accounts for the
pool being automatically allocated during postprocessing.

### Vendored source supplement

Full engine startup imports vendored attention modules that are absent from a
plain shallow checkout with unpopulated upstream submodules. The first full-model
attempt failed before loading with missing
`vllm.third_party.flashmla.flash_mla_interface`. With explicit user approval,
`scripts/repair_vendored_sources.py` copied missing files from the existing
matching installation into the isolated checkout. No existing checkout files
were overwritten, no downloads occurred, and `.venv` was not changed.

For reproduction on the same dependency set, run this supplement after the
source/environment setup and before the full engine smoke:

```bash
.venv-residency/bin/python scripts/repair_vendored_sources.py
```

The supplement records every copied path and SHA-256 in ignored
`experiments/vendored_source_repair.json` (2,074 files). These vendored files are
local source dependencies in upstream submodule directories, not experimental
code modifications; the project script reproduces the supplement without
committing the large bundled files. The source feature patch remains separate.

### Full-model smoke procedure

Run only with GPU-workload approval (explicitly granted for this milestone):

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


## Preserved full-model v4 milestone (2026-11-03)

Both repositories were clean at audit: project `d794c86` on
`feature/verify-pass-residency`, vLLM `b57c2b4` on `feature/cpu-backed-experts`.
These already contain the validated execution implementation; this preservation
step adds documentation, not a new runtime feature. Project origin is
`git@github.com:styvesb/CS2430-final-project.git`; vLLM origin is
`https://github.com/vllm-project/vllm.git`. Neither repository was pushed.

Inspected `experiments/live_full_model_v4/results.json` and `generation.json`:
both agree on prompt `The capital of France is`, token IDs `[12095,13]`, and
output `" Paris."`. Saved diagnostics report:

| Field | Value |
|---|---:|
| Executed MoE layers | 0–47 (all 48) |
| Pinned CPU expert parameters | 96 |
| Expert GPU parameter bytes outside cache | 0 |
| Global cache payload bytes | 75,497,472 (72 MiB) |
| Demand hits / misses | 525 / 2,163 |
| Evictions | 2,155 |
| Total torch GPU allocated bytes | 23,554,990,592 |

The expert budget is distinct from total GPU allocation, which includes ordinary
parameters, KV cache, activations and workspaces. Counters and layer coverage
include profiling/warmup as well as generation; they are not request-only
measurements, hit-rate evaluation, or evidence of improved latency.

Configuration in the committed `residency/full_model_smoke.py`: local
`models/qwen3-target` (Qwen3-30B-A3B), single L40S (reported run hardware), BF16,
one request, eager, no compilation/graphs/quantization/speculation, Triton MoE,
seed 2430, max model length 64, max batched tokens 64, GPU utilization setting
0.5, greedy sampling and two output tokens. Environment flags are
`VLLM_CPU_BACKED_EXPERTS=1`, `VLLM_CPU_EXPERT_CACHE_BYTES=75497472`.
Named `DiagnosticWorkerExtension.get_residency_diagnostics` avoids callable RPC
serialization. Reports match the script's ownership/pass checks, including one
shared context and completed pass state. The report does not independently embed
all configuration fields or hardware metadata; configuration provenance here is
the committed script and supplied run context.

SHA-256 of saved evidence (artifacts remain ignored):

- `results.json`: `25053fe5911139ae84f2174e976b10517e6cba487691db86d16ddb81d06073f1`
- `generation.json`: `4181f2ea78c8ede143f073f54362c2ca9ae38d1ae99519159aa89919ea63230f`

The supplied run context states that main and engine processes exited. The
reported `/tmp/live-full-v4.log` is absent in this session, so shutdown cannot be
independently rechecked from that log. No GPU rerun was launched to replace this
missing evidence. The saved reports were checked directly and consistently.
All 78 existing lightweight CPU tests passed during preservation using:

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 \
  .venv/bin/python -m unittest discover -s tests
```

A fully resident BF16 full-model reference exceeds L40S capacity. Valid generation
and isolated exact comparisons do not prove full-model numerical equivalence.
The current implementation still rejects speculation; its layer-0 pass start
and zero predicted candidates require deliberate integration changes.

The concrete next-stage design is [PREDICTOR_INTEGRATION_PLAN.md](PREDICTOR_INTEGRATION_PLAN.md).
It is a proposal only. First recommended implementation: proposal identity
transport/reset semantics with fake CPU batches, before enabling speculation,
Ridge computation or prediction-guided residency. Implementation awaits approval.

## Milestone 1: proposal identity metadata (CPU validated)

Implemented identity transport only. Speculation is still rejected by the
CPU-backed runtime guard; no EAGLE activation, Ridge invocation, prediction
consumption, cache-policy change or new scheduler-pass ownership is enabled.
Set `VLLM_RESIDENCY_PROPOSAL_IDENTITY=1` only for future explicit identity tracing;
the default is disabled, with no identity D2H snapshots or tracker creation.

Actual V2 path inspected:

1. Speculator factory (`worker/gpu/spec_decode/__init__.py`) selects
   `EagleSpeculator`, a `TargetDependentARSpeculator` subclass. After target
   sampling, V2 `model_runner.sample_tokens` calls `postprocess_sampled` and
   `speculator.propose`. GPU request state holds the actual draft token rows.
2. `DraftTokensHandler.set_draft_tokens` / `get_draft_tokens` feeds
   `take_draft_token_ids` → engine → scheduler draft-update methods. Ordinary
   requests often transport `-1` placeholders, while structured-output requests
   copy real tokens for grammar validation. Placeholder equality cannot identify
   an actual proposal.
3. `Scheduler.update_draft_token_ids` saves the metadata on `Request`; `schedule`
   echoes it in `SchedulerOutput` for scheduled speculative requests. The async
   `update_draft_token_ids_in_output` path echoes it directly alongside the
   placeholder replacement. Existing token trimming/filtering/padding is unchanged.
4. `execute_model` claims an echoed envelope once before request preparation.
   `finish_requests` handles cancellation/preemption; `add_requests` allocates a
   fresh generation, including streaming replacement and request-ID reuse.
   Batch sorting maps request IDs to state rows; identity never relies on rows.
5. Just before the target forward, prepared `input_ids` and `positions` are
   compared against the claimed envelope. These tensors include the actual
   sampled bonus token and GPU request-state drafts, after adaptive preparation.
   No cached execution method reads this metadata in Milestone 1.

Envelopes are primitive dictionaries with worker UUID, fresh request generation,
request ID, worker-monotonic proposal sequence, target start position, two draft
token IDs and their absolute positions. Producer snapshots use the post-sampling
GPU computed-token count: that count is the next target start, and draft positions
are start+1 and start+2. The bonus token is not predicted. Consumer requires the
entire three-row position sequence and both actual draft tokens to match, and
requires exactly two scheduled drafts. It matches the full echoed envelope to
its pending copy before marking an identity matched once.

The scheduler can truncate proposals due to token budget, prefill chunking or
grammar constraints; batching can reorder/reuse state slots; adaptive verification
can reallocate draft rows. Prefill/profile/dummy, non-two-token, adaptive, absent,
replayed or mismatched envelopes produce no matched identity. All pending entries
are claimed/discarded on each step, so delayed/unscheduled pipelines conservatively
fall back rather than retaining ambiguous proposals. Cancellation/preemption and
reuse clear metadata. Preparation/forward/sampling exceptions clear pending,
staged and matched identities plus handler metadata, then propagate unchanged.
A future prediction consumer must use only a successfully matched identity and
must still discard its own mailbox on these reset paths.

CPU tests use fake rows and serialized envelopes, plus the actual two scheduler
draft-update method bodies extracted by AST to avoid importing the GPU runtime.
They cover row reordering, sequence progression, one-shot consumption, request
reuse/cancellation, same-token stale proposals, grammar edits, truncation, wrong
positions, zero drafts, missing/unscheduled envelopes, prefill/profile rejection
and errors before/after matching. This is not an exercised GPU EAGLE path. Extra
D2H snapshots are a debug-only correctness mechanism; performance and speculative
runtime compatibility remain Milestone 2 work requiring approval.

Milestone 1 vLLM commit: `7a2dda7`; exported patch:
`patches/cpu_expert_loading/0004-proposal-identity.patch`. Apply after patches
0001–0003. Final complete CPU suite: **84 tests passed**. No GPU tests were run.

## Milestone 2 configuration: EAGLE-3 demand-only baseline

The speculative guard is narrowed to the existing dense one-layer BF16
`LlamaForCausalLMEagle3` draft, `method='eagle3'`, exactly two speculative tokens,
standard rejection sampling, no adaptive verification and no batch-dependent
draft-token schedule. Target restrictions remain one GPU/request, BF16, eager,
no compilation/graphs, quantization or parallelism. Target expert residency is
still demand-only (`predicted_per_layer=0`) with the 75,497,472-byte global pool;
layer-0/last-layer pass ownership and router/acceptance logic are unchanged.

Inspection confirmed `init_speculator` selects `EagleSpeculator`, which subclasses
`TargetDependentARSpeculator`. `load_eagle_model` loads the draft through the
normal model loader; its `LlamaMLP` is dense and never constructs `RoutedExperts`.
The normal post-load hook finds no CPU-backed methods in that draft and creates
no cache for it. The target's Qwen routed experts continue using the single
shared CPU-backed execution context. EAGLEConfig wraps the original Llama config;
the support guard checks its inner dense config and resolved architecture.

This first baseline explicitly sets `async_scheduling=False`. Inspection showed
ordinary async requests do not send DraftTokenIds back through the scheduler,
so the Milestone 1 scheduler-echo identity path cannot establish an association
there. Synchronous scheduling uses that existing round trip without changing
acceptance. Async scheduling is rejected for this supported speculative path;
future comparisons must retain this setting on both baseline and guided runs.
An initial async startup attempt was stopped before validation; no results are
claimed from it. The interrupted synchronous attempt left no process or saved
report, so it was resumed under the existing GPU approval using persistent logs.

Approved command (existing checkpoints; no downloads):

```bash
.venv-residency/bin/python -m residency.eagle_smoke \\
  --output-dir experiments/eagle_demand_smoke_v3 \\
  > experiments/eagle_demand_smoke_v3.log 2>&1
```

Use a new output directory for reproduction. The smoke uses prompt
`The capital of France is`, greedy sampling, at most 12 output tokens, seed 2430,
max model length/batched tokens 64, Triton MoE, GPU utilization setting 0.5 and
`models/eagle3-draft`. The expected host memory is approximately 80–95 GiB and
GPU peak approximately 25–30 GiB including KV/workspace/draft allocations; the
expert pool itself remains 72 MiB. Estimated runtime is 8–12 minutes, mostly
checkpoint I/O. GPU reruns require approval.

Identity tracing is opt-in through `VLLM_RESIDENCY_PROPOSAL_IDENTITY=1`, enabled
by this smoke. The bounded trace records actual prepared tokens/positions and
whether they match the echoed proposal envelope. Basic proposal/verification
counters are collected only under this flag. Accepted draft tokens are the
scheduled draft count minus the rejection count, excluding the bonus token;
proposed tokens count actual nonnegative draft IDs. Proposals may be generated
but never verified at request termination. Cache counters include startup work.
These diagnostics add synchronous CPU copies and are correctness evidence only.
Ridge inference and prediction-guided prefetching remain disabled.

### Milestone 2 validation completed

vLLM implementation commit: `14baa39`, preserved as
`patches/cpu_expert_loading/0005-eagle-demand-baseline.patch` (apply after 0001–0004).
All **86 CPU tests passed**, including proposal lifecycle tests and new supported /
unsupported speculative configuration checks. Persistent CPU log:
`experiments/milestone2_cpu_tests.log`. No model downloads, retraining, package
installation, original installed source edits, or original environment changes
were made. The isolated checkout/environment and existing scheduler/cache remain.

Successful GPU report: `experiments/eagle_demand_smoke_v3/results.json`;
generation: same directory `generation.json`;
persistent log: `experiments/eagle_demand_smoke_v3.log`.
Main process and engine exited; a subsequent process/GPU check found no smoke
process and 0 MiB GPU memory used. The named diagnostics RPC verified a real
`EagleSpeculator`, a normally loaded dense draft with no CPU-backed methods or
cache, one shared target context, demand-only scheduling and finished pass state.

| Recorded field | Value |
|---|---:|
| Actual proposals / proposed draft tokens | 7 / 14 |
| Verification passes / verified draft tokens | 6 / 12 |
| Accepted draft tokens (excludes bonus) | 5 |
| Supported echoed identities / exact matches | 5 / 5 |
| Target layers executed | all 48 |
| Full expert CPU parameters / GPU bytes outside cache | 96 / 0 |
| Global GPU expert cache payload | 75,497,472 bytes |
| Cache hits / misses / evictions | 2,254 / 6,962 / 6,954 |
| Total torch GPU allocation at diagnostics | 23,555,474,432 bytes |
| Report errors | none |

Output (12 tokens): ` Paris. The capital of the United Kingdom is London. The`.
Token IDs: `[12095,13,576,6722,315,279,3639,15072,374,7148,13,576]`.

The trace includes startup/profile and prefill events with no envelope. The first
verification also has no envelope because Milestone 1 deliberately declines a
proposal produced from a prefill row. The remaining five verification envelopes
match their actual token suffixes and all three target positions exactly; no
supported envelope mismatched. For example, proposal sequence 5 starts at position
13 and predicts token IDs `[7148,13]` at positions `[14,15]`; verification inputs
were `[374,7148,13]` at `[13,14,15]`. Generation/request identity stayed consistent.
The final generated proposal is unused at termination: 14 tokens proposed and
12 verified are expected. The 5 accepted drafts plus 6 verification bonus tokens
and the initial prefill sample account for the 12 emitted tokens in this run.

Evidence SHA-256:

- `results.json`: `780d74b6f2c3e747413f751ff5b54336badb3080874003a44955709b9c5b4330`
- `generation.json`: `af398c88ef9b0964babd69a36db668137d0c84bcac99306fd3c06c14ed929c8a`

Limits: this is one short correctness smoke, with identity-debug synchronization.
Counters include startup and are not performance comparisons. Asynchronous
scheduling, adaptive sizing and other draft configurations remain unsupported.
Full-model numerical equivalence is not established; prior six complete-block
comparisons were exact. No performance improvement is claimed. Milestone 3
(feature capture and Ridge observation mode) remains unimplemented and requires
approval. Future baseline/guided comparisons must both use this EAGLE setup,
synchronous scheduling, equal expert budgets and equal instrumentation.

## Milestone 3 interface: Ridge observation only

`VLLM_RESIDENCY_OBSERVE=1` enables observation (default `0`), requires
`VLLM_RESIDENCY_PROPOSAL_IDENTITY=1`, and validates the existing supported
CPU-backed EAGLE-3 configuration. All Milestone 2 constraints remain: synchronous
scheduling, two draft tokens, single request/GPU, BF16/eager and a 72 MiB global
expert cache. This path never invokes speculative admission or passes scores to
the scheduler; `CachedExecution`, its pass ownership and zero predicted candidates
are unchanged. `DraftResidencyController` is deliberately not called because it
owns scheduling passes; observation reuses only `PredictionMailbox`.

Capture is in `target_dependent_ar/speculator.py`: clone the draft model's
`sample_hidden_states` immediately before the first `sample_draft` in prefill,
and immediately before `sample_draft` in `_generate_draft` for step 1. Both eager
AR decode-metadata paths reach that second point. These are draft model outputs,
not the target/auxiliary inputs that are combined to feed the draft. Clones avoid
buffer reuse. Captures reset at each proposal and are disabled on dummy/profile,
non-two-token or non-single-request proposals. After proposal completion the
worker stacks the two snapshots in draft-step order, copies once to CPU float32,
and publishes only if the existing proposal tracker supplies a valid envelope.
Prefill-produced proposals retain Milestone 1's unsupported-identity fallback.

`residency.observation.RidgeObserver` owns no scheduler/cache. It loads the
NumPy-only `RidgeArtifact` once per worker, default path
`experiments/residency_ridge_alpha10000_v1/draft_ridge.npz` (optional path override
`VLLM_RESIDENCY_RIDGE_ARTIFACT`). The required SHA-256 is fixed to
`3460810461d1735699587dd99794a2c5b16abbae7550c4beaf3a04bce955d2c4`;
the existing schema, shapes, parameter dtypes and finite values are validated
before predictions. Invalid artifacts fail explicitly, without retraining.

Features preserve `(2,2048)`, float16 rounding, float32 C-order flattening,
standardization and `layer*128+expert` output indexing. An exact new CPU test
exposed a precision mismatch in the previous artifact interface: scikit-learn
1.9 casts scaler mean/scale to input float32 before its in-place operations;
the old interface used the float64 parameters directly (fixture differences up
to 5.96e-8). `RidgeArtifact.preprocess` now reproduces those casts exactly.
Coefficients, scaler values, the artifact bytes and data splits are unchanged.
The earlier exported-validation metrics describe the earlier tolerance check;
this correction restores exact scaler preprocessing rather than a new method.
`predict` uses the same separated preprocessing/projection methods as observation.

The mailbox holds one `(48,128)` float32 matrix with a copied proposal envelope.
The tracker retains it only when the scheduler echoes the exact pending identity,
and consumes it once only after actual verification tokens and positions match.
The consumed matrix is discarded, never admitted to a residency plan. Superseded,
missing/mismatched, truncated/unsupported, canceled/reused or failed executions
clear pending state; errors also release feature snapshots. The final unused
proposal is discarded when the worker handles request completion. Diagnostics
record supported captures, predictions, matches, rejection reasons, bounded
identity/shape samples and stage wall times; they do not save feature datasets.

Approved observation smoke command (use a fresh output directory on rerun):

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 \
  .venv-residency/bin/python -m residency.eagle_smoke --observe \
  --output-dir experiments/ridge_observation_smoke_v1 \
  > experiments/ridge_observation_smoke_v1.log 2>&1
```

This retains the Milestone 2 prompt, seed, 12-token limit and runtime settings.
Expected memory is 80–95 GiB host plus about 100 MiB Ridge, 25–30 GiB GPU peak
including KV/workspaces, and the unchanged 72 MiB expert pool. Expected runtime
is 8–12 minutes, dominated by local checkpoint loading. GPU reruns need approval.
Feature-copy wall time includes stack/conversion, transfer and any queued draft
GPU readiness wait; it is not a PCIe-only timing. Preprocessing includes feature
checks/casts/standardization; projection includes bias and finite-score checking.
One-time artifact hash/load validation is excluded. These few per-proposal samples
are correctness diagnostics, not a latency comparison or performance claim.

### Milestone 3 completed validation

vLLM commit: `c166632`; exported patch:
`patches/cpu_expert_loading/0006-ridge-observation.patch` (apply after 0001–0005).
CPU tests cover ordered/non-half-exact features, dtype/shape/rounding/scaler
identity, projection equivalence, SHA/schema rejection, one-shot matching and
stale/mismatched/canceled/error cleanup. The complete suite passed **91 tests**;
log: `experiments/milestone3_cpu_tests.log`.

The approved GPU smoke exited successfully. Both main and engine processes were
absent afterward and GPU memory was released. Persistent evidence:
`experiments/ridge_observation_smoke_v1/{results,generation}.json` and
`experiments/ridge_observation_smoke_v1.log`.

| Observation diagnostic | Recorded value |
|---|---:|
| Supported captured proposals | 6 |
| Predictions | 6 |
| Matching verification consumptions | 5 |
| Rejected unused/stale prediction | 1 |
| Pending score after cleanup | false |
| Artifact loads per worker | 1 |
| Feature shape / dtype | `(2,2048)` / float32 before float16 contract rounding |
| Score shape / dtype | `(48,128)` / float32 |
| Report errors | none |

The prefill-origin proposal retained the existing unsupported fallback. Five
supported identities were consumed exactly once after actual token/position
matching. The sixth predicted proposal was generated at termination and discarded
on the following completion step (`stale_or_unsupported` rejection reason).
No score reached the scheduler. Diagnostic samples retain original worker,
request-generation, sequence, token and position metadata, with measured shapes.

Measured stage wall times over six proposals (four BLAS threads):

| Stage | Median ms | Total ms | Range ms |
|---|---:|---:|---:|
| Feature stack/conversion/copy/readiness | 0.072047 | 2.304316 | 0.069712–1.946499 |
| Contract preprocessing | 0.067472 | 0.470531 | 0.065622–0.134733 |
| Ridge projection/bias/finite check | 2.551986 | 15.551821 | 2.540091–2.798876 |

The first copy was slower than subsequent copies. These measurements exclude
artifact loading and do not separately measure each draft-step clone's enqueue
or GPU cost. Their sum is not a measurement of total incremental end-to-end
latency. Six observations from one request are insufficient for performance claims.

Generated text and token IDs exactly matched the saved Milestone 2 smoke:
` Paris. The capital of the United Kingdom is London. The` (12 tokens).
All 48 target layers executed with 96 full expert parameters on CPU and zero
full expert GPU parameter bytes outside the 75,497,472-byte pool. Cache hits /
misses / evictions were again **2,254 / 6,962 / 6,954**; all counters and output
IDs were checked directly against the baseline JSON. This is a saved-smoke
consistency check, not full-model numerical equivalence or latency comparison.
Speculation remained 7 proposals / 14 proposed tokens, 6 verification passes /
12 verified draft tokens and 5 accepted draft tokens.

Evidence SHA-256:

- `results.json`: `7784cd70d7bce68f771b017b0ed20e01c7921ace514d804444a042f9f1a77f3b`
- `generation.json`: `af398c88ef9b0964babd69a36db668137d0c84bcac99306fd3c06c14ed929c8a`

Remaining limits: observation is synchronous and supports only the constrained
Milestone 2 configuration. Missing or unsupported identities use demand-only
execution; no fallback weights or labels are fabricated. The invalid artifact
case fails explicitly before use. Neither Ridge-guided admission nor changed
pass ownership is implemented. Full-model numerical equivalence, broader request
coverage and performance benefits remain unestablished. Milestone 4 requires
separate approval; no work on it was started here.

## Milestone 4 interface: synchronous bounded guided admission

`VLLM_RESIDENCY_GUIDED=1` enables guided mode (default `0`). It requires the
supported CPU-backed EAGLE configuration and identity validation. It activates the
existing capture/artifact path even if `VLLM_RESIDENCY_OBSERVE=0`; guided mode takes
precedence if both flags are enabled. No artifact, acceptance, routing or transfer
mechanism is changed. The eight-slot / 75,497,472-byte pool is unchanged.

Pass ownership is mode-specific:

- Demand and observation: layer 0 starts `begin_pass(None)`, layer boundaries
  advance it, last layer ends it (the existing lifecycle).
- Guided: identity verification marks a valid envelope without consuming its
  score. Immediately before target `model(...)`, the V2 runner consumes that
  envelope's score once and calls `CachedExecution.begin_forward(scores)`.
  This invokes `begin_pass(scores)` before first MoE demand. Guided layer calls
  require that pass already exists and only advance it; the runner ends it after
  the target forward. There is no second layer-0 initialization.

The runner uses `None` scores for profiling, prefill and missing/mismatched
predictions. The existing scheduler then serves demand only. Invalid score shape
or nonfinite/nonnumeric scores fall back too. Unfinished passes reset to a new
safe demand pass; request removal and exceptions abort active guided state.
Observer and identity error cleanup remains in place. Out-of-order layers or
unbound direct guided layer execution fail explicitly rather than silently
starting another pass. Direct MoE-block guided callers must supply begin/end.

The existing four-layer lookahead, K=8 per-layer ranking, deadline-first admission,
protection release, mandatory override, locks and token grouping are reused
without policy changes. Scores compare within a layer; layer deadline precedes
score in cross-layer ordering. With only eight slots, the earliest layer can
occupy the whole pool; a four-layer window does not promise four resident layers.
All admissions are blocking CPU-to-GPU copies. No transfer/compute overlap is
implemented or claimed. `DraftResidencyController` remains unchanged: its older
combined mailbox/begin API would double-own passes, so this runner bridge uses
the existing observer mailbox and explicit execution lifecycle methods instead.

Accounting records successful full-expert transfers separately:

- `predicted_experts_admitted` and `speculative_loads`: new successful predicted
  admissions (resident protected experts do not increment these counters).
- `speculative_bytes`, `mandatory_loads`, `mandatory_bytes`: expert payload bytes,
  using actual store slot size, including both gate/up and down tensors.
- Cache hits/misses: actual demand lookups per execution group; evictions are total.
- `planning_admission_ns`: wall time for begin/prepare/finish, including synchronous
  predicted transfers and any release fence; this is not pure CPU planning time.
- Lifecycle: guided passes, demand fallbacks, reset counts and reasons. Observer
  diagnostics separately retain matching/rejected predictions and prediction time.

Normal successful execution must satisfy `cache.loads == speculative_loads +
mandatory_loads`, and `cache.misses == mandatory_loads`. Bytes exclude allocator /
protocol overhead and do not attempt partial-transfer accounting after hardware
copy failures. No changes to victim selection or residency capacity were made.

### Controlled GPU correctness comparison procedure

Approved command (fresh output directory required for reruns):

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 \
  .venv-residency/bin/python -m residency.guided_comparison \
  --output-dir experiments/guided_comparison_v1 \
  > experiments/guided_comparison_v1.log 2>&1
```

It loads one model, then runs demand → observation → guided with identical
EAGLE settings, seed 2430, prompt, greedy 12-token sampling, BLAS settings, common
identity tracing/accounting and 72 MiB pool. Prefix caching is explicitly disabled
in every mode to prevent prompt reuse from reducing later modes' work. This is a
documented control setting for this comparison, not a comparison to earlier
prefix-enabled smoke counters. The same two physical slot tensors are reused;
GPU work is fenced before clearing logical residency, counters and pass diagnostics
between requests. These three deliberate cold-cache setup resets are separate
from runtime error/reset counters. One worker's artifact is loaded on first use
in observation and reused in guided mode; no Ridge inference occurs in demand.
Startup uses demand mode; subsequent diagnostics exclude startup work after resets.
Standalone guided-at-start profiling is guarded but not separately GPU-exercised
by this controlled test. Expected memory: 80–95 GiB host plus about 100 MiB Ridge,
25–30 GiB GPU peak including KV/workspaces; expected runtime 10–15 minutes.

This checks output-token consistency, mandatory fallback, identity consumption,
accounting and ownership. It does not establish broad full-model numerical
identity or a latency/throughput benefit. It deliberately does not record request
latency as a performance comparison. CPU-only tests include wrong predictions,
missing/invalid/stale results, single pass ownership, capacity, grouped demand,
consecutive passes and cleanup after cancellation, kernel errors and incomplete
forwards. Milestone 5 evaluation remains unapproved.

### Milestone 4 completed validation

vLLM commit: `f377574`; exported as
`patches/cpu_expert_loading/0007-guided-admission.patch` (apply after 0001–0006).
The final complete CPU suite passed **98 tests**, including deliberate wrong-rank
mandatory loading, deferred/one-shot consumption, stale identity cleanup, invalid
scores, capacity, kernel exceptions and incomplete pass resets. Log:
`experiments/milestone4_cpu_tests.log`. No predictor training, dataset changes,
original installed source changes or environment changes were made.

The approved GPU comparison completed and exited with no errors:
`experiments/guided_comparison_v1/summary.json`, per-mode `{demand,observation,guided}.json`
and generation reports; persistent log `experiments/guided_comparison_v1.log`.
A subsequent process/GPU check found no comparison/engine process and 0 MiB used.
All three modes produced identical 12-token output:
` Paris. The capital of the United Kingdom is London. The`.

All modes executed all 48 target layers, retained 96 full expert CPU parameters,
reported zero full expert GPU parameter bytes outside the pool, and kept the
same two physical slot pointers and 75,497,472-byte budget. Every mode recorded
7 proposals / 14 draft tokens, 6 verification passes / 12 verified tokens and
5 accepted draft tokens. The comparison summary reports `same_output_tokens=true`
and an empty error list.

Per-request cold-cache counts (startup excluded):

| Field | Demand | Observation | Guided |
|---|---:|---:|---:|
| Matching predictions consumed | 0 | 5 | 5 |
| New predicted admissions / speculative loads | 0 | 0 | 1,920 |
| Speculative bytes | 0 | 0 | 18,119,393,280 |
| Mandatory loads / demand misses | 6,578 | 6,578 | 5,667 |
| Mandatory bytes | 62,077,796,352 | 62,077,796,352 | 53,480,521,728 |
| Total successful expert loads | 6,578 | 6,578 | 7,587 |
| Demand hits | 2,254 | 2,254 | 3,165 |
| Total evictions | 6,570 | 6,570 | 7,579 |
| Planning + admission wall time, total ms | 4.797955 | 4.859795 | 1,532.372018 |

All byte/load assertions balanced. Guided execution recorded **5 guided passes**,
**2 demand-only fallback passes** (`prefill` and missing/mismatched prediction),
and **0 runtime resets**. These fallbacks are expected from the original prefill
identity exclusion. Observation and guided each generated 6 predictions, consumed
5 matching scores exactly once, rejected/cleaned the final unused score once,
loaded the artifact once in this worker, and finished without a pending result.
No rejected identity triggered a guided plan.

Prediction stage wall-time medians across six proposals per mode:

| Stage, ms | Observation | Guided |
|---|---:|---:|
| Copy/readiness | 0.072591 | 0.072186 |
| Preprocessing | 0.062786 | 0.062116 |
| Projection/bias/finite check | 2.536648 | 2.507675 |

Timing definitions and exclusions from Milestone 3 still apply. Guided planning
includes blocking predicted transfers; it is not pure ranking time. Request
latency was not benchmarked. In this one request, mandatory loads decreased by
911 but 1,920 speculative loads increased **total transfers by 1,009 experts /
9,522,118,656 bytes**. This is evidence of a transfer tradeoff, not a performance
improvement. No policy tuning or predictor optimization was performed.

SHA-256 of per-mode evidence:

- `demand.json`: `c89489a51bfa75a744fc8c86b29fc3428716b33d67bc4c6c0144eb74dd832332`
- `observation.json`: `48d29dd5352911b2e9d3efcf16af54d15f6f56d25c40b83dfd185529cd0509a1`
- `guided.json`: `ce0f9a63a4b947cf1f3d86523fb3b2c31516d9aadfe6208cd608972f797e4ddf`

Limits: one prompt and token-output consistency do not establish general or
full-model numerical equivalence. Wrong predictions and exceptional transitions
were tested on CPU; the GPU run used the actual Ridge model, including mandatory
loads for prediction misses. Direct guided-at-start profiling was not separately
GPU-tested. Mode transitions/cache resets are comparison-only controls; production
configuration should be fixed for a worker. No asynchronous transfers, overlap,
performance evaluation, horizon correction or Milestone 5 work was implemented.
Milestone 4 is complete; further work requires approval.

## Milestone 5 Phase A — measurement preparation only

Audit confirmed that a speculative load followed by demand is a hit, not another
mandatory load. New CPU coverage checks this explicitly. Load-origin tags count
that demand-hit subset without affecting eviction decisions. Existing successful
load/byte invariants also passed on all saved Milestone 4 reports. Guided pass
ownership and fallback remain unchanged and their prior tests pass.

Added host-clock decomposition for speculative/mandatory admission, existing
load fences/copies, planning control/release waits, feature clone enqueue and
existing identity-readiness waits. No new CUDA synchronization was added to the
normal path. A mode-switch diagnostic bug was also fixed: an existing observer
is inactive when both observation/guidance are disabled, avoiding spurious score
consumption/rejections in later demand-only blocks.

`residency.measurement` provides CPU request clocks and accounting checks;
`residency.performance_eval` prepares frozen validation plans and a future GPU
streaming driver. Offline enqueue forces FINAL_ONLY, so that driver uses the V1
engine cumulative-output API for client TTFT/decode observation. It is CPU-tested
with fake streaming outputs but has not been GPU-exercised. No GPU evaluation ran
in Phase A. Original installed vLLM, `.venv`, Ridge weights, dataset and policies
are preserved. Full commands, prompt IDs, timing definitions, cold/warm policy,
memory/runtime/cost estimates and approval gates are in
[PERFORMANCE_EVALUATION_PLAN.md](PERFORMANCE_EVALUATION_PLAN.md).

Prepared CPU-only manifests: `experiments/performance_pilot_plan_v2/manifest.json`
and `experiments/performance_plan_v3/manifest.json`. Pilot: one validation prompt,
6 measured / 12 total requests. Full baseline: three validation prompts,
36 measured / 72 total requests with reversed mode order across two repeats.
Neither GPU command was run. Phase B requires approval, preferably for the API
pilot first; Phase C decisions are deferred until fixed-baseline measurements.

Phase A preservation: vLLM commit `3e1f5ff`, exported as
`patches/cpu_expert_loading/0008-measurement-preparation.patch` (apply after
0001–0007). The final complete CPU suite passed **105 tests**; persistent log:
`experiments/milestone5_phaseA_cpu_tests.log`. Both frozen manifests were prepared
on CPU, and the changed Python sources passed parse/whitespace checks. The
original installed vLLM source hash inventory remains unchanged. There are no new
GPU timing results from this phase, and the evaluation driver must pass its live
streaming pilot before full baseline results can be trusted.

### Phase C1 instrumentation status

Bounded per-load lifecycle tracking, eviction-to-reload links, categorized host
transfer/fence timers and scheduler component counters are implemented in the
project integration layer. Existing cache decisions, pass ownership and blocking
transfer fences are preserved; isolated vLLM source requires no changes. See
`PERFORMANCE_EVALUATION_PLAN.md` under Phase C1 for metric definitions, nesting,
warm-cache cohort handling and bounded-history limitations. GPU validation and
performance evaluation of this instrumentation remain pending approval.

### Phase C2A — configurable speculative selection budget

Set `VLLM_RESIDENCY_PREFETCH_BUDGET` **before worker/model construction**. The
project's `CachedExecution` reads it once and accepts `0`, `2`, `4`, `6` or `8`;
unset means `8`, preserving previous behavior. Invalid values raise an error.
For example, export `VLLM_RESIDENCY_PREFETCH_BUDGET=4` in the environment of an
otherwise supported CPU-backed runtime invocation. Guidance must still be enabled
explicitly. Demand/observation modes select zero predicted experts regardless of
the configured budget; switching back to guidance restores the configured value.
`execution.prefetch_budget` and `execution.active_prefetch_budget` in diagnostics
record the configured and active counts.

This limits the existing per-layer predicted selection, not router top-k,
mandatory expert execution or cache slots. Ranking remains per layer, with
existing residency/ID tie breaks; lookahead remains four. Zero disables
speculative admissions while retaining guided pass ownership and Ridge prediction.
Every actual routed expert is still mandatory, including unions exceeding cache
capacity through existing token grouping. There is no limit on mandatory loads.
Selected experts may be reloaded after eviction, so K is not a strict per-pass
transfer-count cap. Changes in cache residency can make total transfers and
latency non-monotonic as K varies. Smaller K reduces protection/window candidates
but does not reduce Ridge work or the initial full 128-expert ranking per layer.

The frozen Phase B/C1 performance driver still declares K=8 and rejects a
conflicting environment setting before model loading. A future budget experiment
needs a separately approved explicit protocol; existing manifests/results are
unchanged. No GPU tests were run for C2A.

### Phase C3 — slot-count capacity and controlled sweep

`VLLM_CPU_EXPERT_CACHE_SLOTS=8|16|32|64` must be set before worker/model
initialization. With neither slots nor a legacy byte budget specified, the
runtime allocates eight experts. The post-load binding computes bytes from real
CPU expert tensors before GPU allocation. Explicit slot counts allocate exactly
that many experts; a simultaneous byte limit must cover them. The legacy byte
interface remains supported. Insufficient expert owners, invalid counts, or less
than the allocation plus a 1 GiB free-memory reserve fail before allocating slots.
The vLLM loading hook now passes an absent byte setting as None rather than a
hard-coded 72 MiB default; all routing/kernel/synchronization paths are preserved.

Diagnostics include configured/actual capacity, payload bytes, expert size,
occupied slots, per-request peak occupancy and fixed buffer pointers. Warm resets
start peak occupancy at the retained occupancy. Request snapshots include GPU
free/allocated/reserved memory, outside request timing. Repeated speculative
admissions are counted by expert identity within each pass using a bounded set;
this is instrumentation only and never suppresses an admission.

Canonical checkpoint expert size is read from gate/up/down BF16 safetensors
metadata at plan preparation, and checked again against worker tensor ownership.
For these weights, the pools are 72/144/288/576 MiB. Capacity protocols are
`capacity-smoke-v1` (16 slots, 12-token cold demand/guided checks) and
`capacity-sweep-v1` (8/16/32/64 slots, demand/guided, cold/warm, K=8).
Frozen pilot/budget manifests are unchanged. Larger capacities naturally allow
larger token groups under the existing execution adapter; this is a capacity
consequence, not a routing or grouping-policy change.

### C4C — isolated asynchronous transfer backend validated

The explicit `store.open_transfer_backend()` factory supports
`VLLM_RESIDENCY_TRANSFER_MODE=sync|async`, default sync. This factory is **not called
by live vLLM**; all existing loading/execution behavior stays synchronous. Async
mode uses one dedicated stream, fixed expert buffers, borrowed pinned CPU sources,
nonblocking copies and generation-bound ready/reader events. Bounded ordered
reuse retains at most one retiring predecessor per physical slot; it waits on
already-recorded readers before overwriting weights. No eviction-policy changes.

Validation v4: **183 CPU tests, ten required GPU cases and one separate concurrency
diagnostic passed** on L40S / torch 2.13.0+cu130. Both projections of eight real
Qwen3 experts copied exactly into an eight-slot 72 MiB pool. The reader-lifetime
case verified exact A/B values and GPU event ordering while submitting B before
A's reader finished. A 36-reuse stress case and repeated teardown passed capacity,
metadata, accounting and tensor-allocation checks. Results are preserved under
`experiments/async_transfer_correctness_c4c_v4/`; previous failed and debugging
artifacts remain unchanged.

See [ASYNC_TRANSFER_DESIGN.md](docs/ASYNC_TRANSFER_DESIGN.md) for the interface,
state machine, reproduction command, test-only conservative metadata deferral,
synchronization boundaries and limitations. This proves isolated copy/lifetime
correctness only. Live execution integration (C4D), full-model numerical
equivalence and performance improvements are not established by these tests.

### C4D — live async cache execution validated on a short smoke

`VLLM_RESIDENCY_TRANSFER_MODE=async` now binds C4C's backend to the shared target
cache. Default sync remains unchanged. LOADING mappings reserve capacity;
mandatory groups wait on their own ready events and record readers after the
original fused MoE kernel/output clone. Chosen busy slots retain their victim
identity; third-generation speculative admissions may skip, while mandatory work
waits only for that slot's predecessor. No predictor/routing/grouping policy change.
Runner exception/removal and shutdown drain async state, including demand mode.

187 CPU tests passed. The approved four-request, one-load GPU correctness smoke
at 64 slots passed synchronous demand/guided references and both async modes.
All 12 output token IDs and speculative counts matched (7 proposals, 14 proposed,
6 verifications, 12 verified, 5 accepted). All 48 layers executed with pinned CPU
expert ownership and a stable 576 MiB pool; pending operations drained cleanly.
Results: `experiments/async_inference_c4d_v1/`. See
[ASYNC_INFERENCE_INTEGRATION.md](docs/ASYNC_INFERENCE_INTEGRATION.md) for the deadlock
review, reproduction, remaining fences, queue limitations and validation boundary.
Async was enabled at a drained post-load boundary for the paired references;
startup profiling with async-at-construction was not separately GPU-tested.
No benchmarking, speedup claim, or full-model numerical-equivalence claim.

### C4E — async instrumentation and saved-trace analysis

Finalized from the existing `7417bbc` work checkpoint without new GPU runs.
193 CPU tests passed. Saved 24-token sync/async demand/guided and profiler requests
matched tokens, acceptance and loading counts; async-at-construction and shutdown
passed. CUPTI hardware traces showed no expert-H2D/fused-expert kernel overlap,
with 60.258 ms speculative-DMA overlap with other GPU model kernels in guidance.
No speedup is claimed. See [C4E_REPORT.md](docs/C4E_REPORT.md) for per-case results,
FIFO observations, timing semantics, missing measurements and C4F recommendations.
Metrics default off; no scheduler optimization or C4F implementation was added.

### C4F — four-way warm-request benchmark

Two startups and 44 requests completed with 20 measured warm repetitions (five
per configuration), 64 slots, K=8 and the frozen validation prompt. All tokens,
speculation counts, accounting, buffer pointers and drained lifecycle checks
passed; 195 CPU tests passed. Median latency: sync demand 12.669 s, async demand
11.676 s, sync guided 13.483 s, async guided 11.692 s. Guided async did not beat
async demand on this prompt (+0.133%). No statistical significance or FIFO
causality is claimed. Heavy async timing/queue instrumentation was disabled;
missing queue metrics are documented rather than inferred. Results are preserved
in `experiments/async_comparison_c4f_v1/`; see [C4F_REPORT.md](docs/C4F_REPORT.md)
for protocol, individual measurements, limitations and reproduction. No policy
optimization or C4G work was implemented.

### O2 — opt-in ground-truth tracing and Oracle-K8 replay

Implemented CPU-tested exact three-position routing recording and preloaded
semantic-identity replay at the existing V2 runner pass-start boundary. Oracle
scores rank per-layer frequency, earliest use, then expert ID; unchanged K8,
four-layer lookahead, scheduling, cache and async execution serve actual routing.
Ridge remains the default. Replay checks prepared tokens/positions before scores
and actual expert IDs at each layer; invalid replay fails explicitly. 205 CPU tests passed; no model
startup or GPU benchmarking was performed. See [ORACLE_K8.md](docs/ORACLE_K8.md)
for flags, trace format, reset semantics, overhead metrics and the O3 validation
gate. Existing C4F artifacts and protocols remain unchanged.

### O4 — opt-in Belady-style eviction (CPU validation only)

`VLLM_RESIDENCY_EVICTION_POLICY=belady` uses the preloaded Oracle-K8 future-access
index to choose farthest-next-use legal victims. Default eviction, K8 ranking,
four-layer lookahead, prefetch opportunities and the async transfer/reader
lifecycle are preserved. The live experimental scope is 64 slots and one validated
request trace; unsupported passes use default eviction. All 221 CPU tests passed.
No GPU experiment or latency improvement is claimed. See [ORACLE_BELADY.md](docs/ORACLE_BELADY.md) for
candidate rules, finite-trace limitations, lookup metrics and validation status.

### O4 — real-model Belady correctness and conditional benchmark

One startup completed the audited correctness request and 15 warm measurements.
All output, acceptance, routing, victim legality, capacity, accounting and cleanup
checks passed; 223 CPU tests passed. Median async latency: demand/default 11.657 s,
Oracle-K8/default 11.068 s, Oracle-K8/Belady 11.030 s. Belady reduced total loads
by 101 (-0.714%) and median latency by 0.339% versus default Oracle-K8 on this
prompt. Its 241.598 ms lookup bracket is nested in total victim selection, whose
median increased by 41.745 ms. This is a modest single-prompt observation, not a
global optimality/significance claim. See [ORACLE_BELADY_REPORT.md](docs/ORACLE_BELADY_REPORT.md).
No predictor, scheduler policy implementation or transfer backend changed during
validation; only drained benchmark policy switching and correctness checks were added.
