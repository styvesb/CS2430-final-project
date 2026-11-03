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
