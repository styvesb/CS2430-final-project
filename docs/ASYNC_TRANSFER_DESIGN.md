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

### C4C validation status — stopped on first GPU failure

The full CPU suite passed 167 tests (159 existing plus 8 backend tests).
The first isolated GPU attempt on L40S / torch 2.13.0+cu130 failed at
`Delayed transfer already complete`: the ready event had completed before the
post-marker assertion inspected it. The test uses a finite GPU sleep and performs
host dispatch plus compute-stream synchronization before that assertion. This
observation cannot distinguish elapsed delay/first-use overhead from an implicit
synchronization. It does not establish asynchronous behavior or value corruption.
No tensor-equivalence assertion was reached; repeated initialization and real
checkpoint cases were not run. No GPU retry or full inference was launched.
Artifacts are preserved at `experiments/async_transfer_correctness_c4c_v1/` and
`experiments/async_transfer_correctness_c4c_v1.log` (ignored).

C4C remains unvalidated and uncommitted. Before another approved attempt, improve
the diagnostic to warm the exact operations and record enqueue/copy/marker timing
separately, so an expired artificial delay is distinguishable from blocking.
Do not proceed to live execution integration (C4D) from this state.

### C4C-Fix v2 — controlled gate failed; no retry or commit

Replaced finite sleeps in the isolated test with a test-only native CUDA host
function (`cuda_test_gate.c` / Python ctypes wrapper). The callback waits on a
CPU-releasable condition variable, makes no CUDA/Python calls, and has a 10-second
native timeout independent of Python's GIL. The helper is compiled using existing
`cc` into the ignored output directory, without environment changes. Gate
explicit-release, timeout, and release-before-entry CPU tests pass.

The initial test now preallocates diagnostic tensors and checks event readiness
immediately after backend.load, before marker work, stream waits, or device
synchronization. Gate release is in cleanup; a 120-second outer process timeout
bounds the suite as well. The same gate controls second-projection readiness and
reader retirement later in the suite. A partial-copy dispatch-failure test was
also added (injected exception after a real first copy, not a deliberately damaged
CUDA context).

Full CPU suite: **170 passed**. GPU v2 failed at the first check:
`Submission waited until native gate timed out`. Thus load returned after the
controlled callback expired, even without v1's intervening marker allocation or
compute-stream synchronization. This is evidence of host blocking within the
controlled submission path. The available trace does not localize the blocking
API or distinguish backend/PyTorch synchronization from driver behavior specific
to the queued host callback. CUDA_LAUNCH_BLOCKING and the inspected allocator/
sanitzer overrides are unset. No successful async-submission claim is justified.

V1's finite-delay assertion was insufficient evidence either way: it checked only
after marker allocation/work and a compute-stream host wait. Its exact elapsed
interval and blocking API cannot be recovered from that log. V2 removes that
ambiguity in ordering, but cannot yet identify the underlying blocking operation.
A future approved diagnostic should trace each CUDA-facing stage (stream setup,
projection copy 1/2, lazy event creation/record), and compare against a native
stream-memory wait gate to distinguish host-callback-specific effects.

Saved v2 failure: `experiments/async_transfer_correctness_c4c_v2/results.json` and
adjacent `.log`; CPU suite log is in the v2 directory. V1 artifacts are unchanged.
The synthetic tensor-equality, separate-w2, reader/reuse, repeated lifecycle,
error-injection, and real-weight GPU cases were not reached. No automatic GPU
retry, commit, push, full inference, or C4D work was performed. C4C acceptance
criteria remain unmet.

### C4C-Debug — one-shot A–E operation traces

Optional `debug_trace` on the explicit backend factory receives CPU monotonic
start/end records for load, lifecycle updates, stream entry/exit, both projection
copies, lazy event construction/recording, queries, waits and boundary drains.
It defaults to None and adds no CUDA synchronization. The standalone
`scripts/cuda_transfer_debug.py` uses a 512-record bounded sink, preallocated
BF16 tensors and warmed contexts. A–D load no residency runtime; E alone does.
Each case runs exactly once in a separate process with a 30-second timeout.

Results: `experiments/async_transfer_debug_v1/report.md`, `summary.json`, per-case
`operations.jsonl`, and `operation_timings.csv`. Full CPU suite: **172 passed**.
With ordinary queued GPU work, PyTorch and backend returned while readiness was
still pending (0.524 / 1.267 ms submission+query; subsequent completion around
0.49 seconds). In C/D/E_gate, `HostGate.arm` itself took about 3000.6 ms and the
3-second native timeout had already expired before copy submission. E_gate load
then took 1.823 ms. This isolates the long wait to the host-gate setup boundary,
which reproduces without residency. It does not identify the lower-level call
inside arm (driver launch versus start polling); no additional GPU attempts ran.
No evidence here justifies changing the backend. The host-callback gate must not
be used to certify unresolved-transfer semantics. See the versioned report for
safer validation proposals and limits. V1/v2 remain preserved; C4C full lifecycle
validation remains incomplete. No commit, push, or C4D work.

### C4C-Final: bounded ordered replacement (isolated only)

The required GPU suite no longer imports or builds the native host gate. The
historical helper/debug scripts remain available to reproduce the earlier
investigation. All old artifacts are preserved.

To satisfy nonblocking physical reuse, the lifecycle now supports
`reserve_ordered(..., retiring, establish_dependencies)` and the explicit backend
API `load(..., retiring=old_handle)`. The caller first logically evicts the old
load after every acquisition has a recorded reader completion. The backend queues
transfer-stream waits on those established reader events and any unfinished old
write event, then submits both replacement copies and its new ready event. There
are at most two metadata generations per physical slot, with one retiring
predecessor and one current occupant. A third generation gets WouldBlock until
poll retires the predecessor. No victim selection or live policy changes occur.
The ordinary reservation path retains its conservative backpressure behavior.

Old public handles become stale immediately on ordered reservation, while their
internal write/reader records remain retained and counted. Poll settles the old
record before publishing READY for the successor. Even a spuriously early fake
successor completion cannot bypass the predecessor. At most 2*capacity reader
records are allowed by the isolated backend; the standalone C4B default remains
capacity. Reset/abort/close include both generations in pending accounting.

The dependency DAG is:
old ready -> compute wait -> old reader -> recorded reader completion -> transfer
wait -> replacement w13 -> replacement w2 -> replacement ready -> compute wait
-> replacement consumer -> recorded replacement reader completion. Every wait
references an event already recorded; no transfer waits on a future reader. CPU
source weights and fixed GPU buffers remain retained by the store/backend until
completion. CUDA errors poison the backend without publishing uncertain readiness.

Final validation command (requires approval for GPU use):

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 \
.venv-residency/bin/python -m residency.async_transfer_correctness \
  --checkpoint models/qwen3-target \
  --output-dir experiments/async_transfer_correctness_c4c_v3
```

Each of synthetic, reader reuse, injected partial-copy failure, repeated teardown,
real expert copies and bounded reuse stress runs once in a separate child process
with a 45-second timeout; any failure stops the parent without retry. Finite GPU
sleep only creates ordinary pending work. Assertions also require actually pending
completion queries, exact GPU consumer outputs and cross-stream CUDA event order.
The reader case submits B while A's reader is still pending, checks A remains
correct, and verifies B's first-write timestamp follows A's final-read timestamp.
This is isolated copy/lifetime correctness, not a latency benchmark or evidence
of useful full-model overlap. Normal operations have no device-wide fences;
construction adds its initial allocation-order wait, and boundary drains wait on
the two owned streams. No C4D live hot-path integration is enabled.

#### C4C-Final v3 outcome — validation failed, stopped

Full CPU suite passed **180 tests**, including eight new ordered-reuse tests.
The one approved GPU attempt stopped in synthetic at
`No pending ordinary GPU work left during independent computation`.
Initial assertions had already observed a recorded-but-pending ready event after
load returned, preserved LOADING, and a mandatory join without another transfer.
The subsequent marker add/event had finished by a later query, at which point
the expert's finite ordinary backlog had also finished. The marker add kernel
was not included in fixture warmup. First-use kernel loading or resource ordering
are hypotheses; this run has no operation-level timing to distinguish them.

This later pending assertion still imposes a temporal overlap requirement on a
finite workload. It is not proof of slot corruption or a blocking initial load.
A future approved test repair should warm the exact marker operations or report
that overlap observation without using it as a prerequisite for copy/lifetime
correctness. The explicit reader-event/transfer-wait checks remain required.

Artifacts: `experiments/async_transfer_correctness_c4c_v3/summary.json`,
`synthetic/results.json`, `synthetic.log`, `diagnosis.json`, `cpu_tests.log`, and
adjacent `.log`. Reader reuse, partial-failure injection, repeated teardown, real
weights, and bounded stress were not reached. No retry or commit occurred, and
C4C acceptance remains unmet. All existing uncommitted work and earlier artifacts
are preserved. No C4D integration or vLLM submodule changes.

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
