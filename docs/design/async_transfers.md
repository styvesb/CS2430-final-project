# CPU-testable expert transfer contract (C4B)

This contract is not enabled in the live runtime. `ExpertCache`, its scheduler,
blocking `TorchExpertStore`, execution grouping, and vLLM are unchanged.
`TransferLifecycle` owns metadata only, never tensors or eviction policy.

## State and ownership

Each slot holds at most one immutable `LoadIdentity`: expert key, slot,
monotonically increasing slot generation, globally increasing local load ID,
mandatory/speculative origin, and immutable request-generation/pass attribution.
Request generations are caller supplied; reusing a request ID must use a new
request generation. Neither IDs nor slot generations reset.

EMPTY -> LOADING (reservation, not readiness) -> READY (successful submitted
transfer completion). LOADING/READY -> RETIRING removes logical residency.
RETIRING -> EMPTY only after submitted writes and all acquired readers finish.
Failed transfers retire; partial weights never become READY. Unsubmitted
reservations can retire without writes. Invalid transitions raise LifecycleError;
resource pressure raises WouldBlock. Stale handles raise StaleLoad and cannot
change the slot's new occupant.

Reservation and submission are distinct. A LOADING mapping deduplicates admissions.
`demand()` returns that same immutable handle and counts an in-flight hit, leaving
its original attribution/origin intact. `acquire()` requires READY in this CPU
contract; a future stream-aware backend must establish a ready-event wait before
allowing GPU execution of a pending load. Each acquisition returns a unique reader
ID; `release()` attaches a completion event, not an assertion that GPU reads ended.
Logical eviction is forbidden while an acquisition has not yet attached its
completion event. After release it is allowed, but physical reuse waits for readers.

## Ordering and bounds

Single CPU owner: no callbacks mutate metadata from CUDA/background threads.
`poll()` queries events and applies transitions. Events expose `query()` and
`error`; completed errors mean the operation has stopped accessing storage.
A CUDA backend must explicitly provide that guarantee, or poison/terminate the
worker rather than clear unsafe storage. ManualEvent models this on CPU.

Reserve -> submit both projections -> completion -> acquire -> kernel/clone ->
release with reader event -> logical eviction -> reader completion -> physical reuse.
Transfer and reader completions may arrive out of order across slots. Duplicate
admission never replaces an existing event. Event completion alone cannot mutate
metadata without validating the immutable load handle.

There are capacity slot records and at most max_readers (default capacity) reader
records total, plus fixed-name aggregate counters. No unbounded history, replacement
queue, per-request map, or retained completed events. Repeated requests for a busy
victim get WouldBlock; the caller polls/drains and retries that same decision.
This preserves victim ranking for equivalent logical inputs. No spin loop or
implicit alternate victim is provided. Unreleased acquisitions require the owner
to release them; they cannot safely be guessed complete.

## Reset and failures

`reset(warm=True)`, `abort()`, `switch_mode()` and `close()` quiesce new reservations
and acquisitions. They retain all pending metadata and return False until writes
and readers drain. Warm reset preserves successful loads with their original
attribution; cold reset/abort/close retire everything. Aborting a pass is deliberately
conservative here (cold cache). Repeated control calls must use the same operation.
Counters are lifetime totals and never disappear at request reset. Snapshot
partitions reservations into completed, failed, canceled-before-submit, and pending;
submitted transfers partition into completed, failed, and in-flight. These CPU
completion counters do not represent DMA timing or existing runtime metrics.

## Synchronous boundary and C4C

`load_synchronously(store, handle)` adapts the actual store.load(key, slot) interface
using an immediately completed event; exceptions are recorded as transfer failures
and re-raised. This is opt-in and does not wrap/replace the default runtime.

C4C must connect reservation/readiness to ExpertCache, scheduler demand and group
release, real pinned-owner lifetimes, stream waits/reader events, bounded event
reaping, error poisoning, and runner reset/abort. Preserve victim ordering and
mandatory priority. Pending reservations consume capacity. Buffer addresses and
slot byte budgets must remain fixed. CUDA tests must prove dependency ordering,
no overwrite during reads, cleanup, output equivalence, and bounded ownership
before any performance claims. No CUDA implementation or overlap claim exists here.

## C4C isolated CUDA backend

The backend is implemented in `residency/cuda_transfer.py`, outside all vLLM hot
paths. Existing runtime `load()` stays blocking regardless of environment. Only an
explicit `store.open_transfer_backend()` reads
`VLLM_RESIDENCY_TRANSFER_MODE=sync|async` (default sync); an explicit mode argument
also works. Async requires one visible GPU, two BF16 buffers and contiguous pinned
CPU sources. It creates one transfer stream per store, captures the creating
compute stream and CPU thread, and rejects other streams/threads or graph capture.
Do not attach it to a store already used by live ExpertCache. While attached,
async stores reject direct blocking `store.load()` calls.

Example (isolated consumer, not live vLLM):

```python
from residency.transfer_lifecycle import Attribution
backend = store.open_transfer_backend('async')
handle = backend.load((0, 7), 'speculative', Attribution('request', 1, 1))
reader = backend.acquire(handle)  # inserts GPU wait if still LOADING
# Launch consumer on the creating compute stream using store.buffers[...][handle.slot].
backend.release(handle, reader)  # records reader completion on that stream
backend.evict(handle)           # logical removal; physical slot may stay RETIRING
backend.poll()                  # query without host synchronization
backend.drain()                 # close at a safe boundary
```

C4B `acquire` now accepts an optional `establish_dependency(completion)` callback.
It checks reader capacity first, invokes the callback only for submitted LOADING
loads, and reserves the reader without changing LOADING to READY. The backend
validates the completion's handle and recorded status before compute waits.
Handles are canonical objects: reconstructed/foreign equal-valued handles are
rejected. This also prevents old handles from a different store matching a new
store's local IDs. Reservations/generations remain owned solely by C4B.

Both projection copies are enqueued with `non_blocking=True` on the transfer
stream, followed by one ready event. A recorded event is not a completed event;
only query-success permits READY. Reader release records another event after all
consumer work. C4B keeps busy slots RETIRING until both writes and readers query
complete, returning WouldBlock on replacement attempts. There is no replacement
queue, reader-event wait on future compute, or change to victim selection.

Normal operations use event queries and GPU-side waits, never device-wide or host
completion fences. Creation adds a one-time transfer-stream wait on the creating
stream for buffer allocation ordering. `drain('warm'|'cold'|'abort'|'mode'|'close')`
conservatively synchronizes these two streams. Unreleased acquisitions still
require explicit release. Close is permanent: create a fresh store for a new
backend, keeping one dedicated stream per store. Source/store references remain
retained through close; weights must remain immutable (the API cannot prevent
external tensor mutation). External buffer access must obey acquire/release.

Any CUDA exception poisons the backend and preserves storage/metadata; later
operations fail closed. No failed-copy event is fabricated and no sync fallback
executes uncertain weights. Worker termination is required after poison; automatic
recovery is outside this stage. No background worker or CUDA callbacks are used.

CPU tests precede the approved isolated suite:

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 \
.venv/bin/python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 \
.venv-residency/bin/python -m residency.async_transfer_correctness \
  --checkpoint models/qwen3-target \
  --output-dir experiments/async_transfer_correctness_c4c_v1
```

Use an unused output directory. Synthetic tests intentionally delay transfer and
reader streams using PyTorch's test sleep primitive, verify independent compute
finishes while a transfer remains pending, pause between actual w13/w2 copies,
check GPU wait acquisition without READY publication, reader-safe reuse, exact
values, fixed pointers/allocation, accounting and repeated construction/teardown.
Only after synthetic success, copy eight existing checkpoint experts into an
8-slot (72 MiB) pool. No model, MoE inference or performance benchmark runs.
CPU equality checks and stream synchronization in the test are explicit validation
boundaries. This proves asynchronous submission and dependencies, not useful
full-model compute/transfer overlap or a performance improvement.

C4D still needs live cache/scheduler and execution-group wiring, runner cleanup,
pending-hit accounting, CUDA error propagation, and approved real-block numerical
validation before full-model use. C4C does not enable that integration.

### C4C-v4 final verified status

**183 CPU tests and all ten independent GPU correctness cases passed**, plus the
separate concurrency diagnostic. Results and detailed limitations:
`experiments/async_transfer_correctness_c4c_v4/report.md`, `summary.json`,
`acceptance.json`, per-case results/logs, and `cpu_tests.log` (ignored artifacts).
Each case ran once in a fresh process with a 45-second timeout. Unlike v3, a
case failure would be retained without skipping unrelated cases. No failure or
retry occurred in v4.

Required cases cover exact BF16 projections; consumer ready-event dependencies;
duplicate LOADING demand joining; reader lifetime; two-generation bounds and
mandatory progress; stale events; injected partial-copy failure; initialization,
reset/abort/close; eight real checkpoint experts; and 36 slot reuses over three
epochs. Real expert payload is exactly 75,497,472 bytes. Both projections matched
exactly. Source ownership, fixed pointers, transfer accounting, metadata bounds,
and return to baseline tensor allocation on repeated teardown passed.

Test-only conservative CPU reaping deferral exercises LOADING/RETIRING branches
without depending on GPU speed. It never falsifies CUDA event completion or skips
GPU waits/copies/readers. Normal poll is restored for final accounting. CPU manual
events separately test unfinished and out-of-order completions. The dedicated
join case's GPU copy had already finished by its physical query; the logical
LOADING load still correctly deduplicated. No physical-pending threshold is
required for correctness.

The reader case submitted B while A's reader was still pending, and checked exact
A readback and B contents. GPU event timestamps put B's first write 0.002048 ms
after A's final read. Replacement queued the established reader event wait before
both copies. This validates ordering, not a latency result. The separate async
diagnostic observed pending readiness after submission (0.180264 ms host time),
with independent work producing the correct result. It does not establish useful
compute/transfer overlap. No assertion requires a transfer to remain pending
after that independent work.

For reproduction, use the final command above with a new unused output directory
(such as `experiments/async_transfer_correctness_c4c_v4_reproduction`). Native gate
code is historical debug tooling and is absent from required GPU validation.
No full inference, benchmarking, routing/predictor/scheduler change, or C4D
integration occurred. The original installed runtime/environment is preserved.
