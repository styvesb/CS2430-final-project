# First GPU trace: offline recovery

The 20261106T024604.562603Z run saved one 313,425-event worker shard.
Every line parses, event IDs are unique, and sequences run from 1 through
313425 without gaps. The producer ID starts with frontend PID 8242, but all
recorded event PIDs are worker PID 8281. vLLM forks after the frontend imports
execution_trace, inheriting the collector UUID, output path, and in-memory state.
Worker flush publishes first; frontend flush collides. The frontend exception
handler retries because its process-local flushed_path is still None. Existence
alone was not used to infer successful writing: the entire shard was parsed and
its sequence checked. This is a structurally intact worker shard, not a complete
request capture. Frontend metadata/submission/completion and final worker metadata
are absent. No raw producer file was modified.

The fix resets collector/context state after fork. Finalization freezes the
snapshot under the lock, writes and fsyncs a unique staging file, then publishes
with an exclusive hard link. Repeated successful flushes return the same path;
failed staging files remain for inspection and explicit retry writes a fresh
snapshot. Canonical collisions raise. Cleanup attempts once, adds a note on
failure, and never masks the original exception or retries finalization.
Tracing remains opt-in; inference/scheduling and the vLLM pin are unchanged.

Recovery outputs live under the original directory's offline_recovery/:
execution_trace.jsonl, execution_report.md, recovery_summary.json.
Recorded scheduler emissions decode to ` Paris. The capital` (four tokens).
Core receipt to last scheduler emission spans 16149.322037 ms, including tracing
perturbation; frontend duration is unavailable. There are four target passes
(one prefill, three verification), three prediction publications and two
consumptions. The third publication has no observed consumer.

Validation reports six gaps, one uncertainty and one violation. The violation
is an accepted-prefix mismatch at event 308614: scheduler proposal values are
[-1, -1] placeholders, while sampled output contains actual IDs. This is an
unresolved instrumentation defect, not evidence of incorrect model inference.
There are 192 routing rows events and 3818 transfer enqueues. Cache transitions
include 3818 reservations, submissions, completions, READY transitions and
evictions, plus 3699 acquisitions/releases/reader completions. No cache ordering
violation is reported. Missing final boundaries prevent a completeness claim.
CUDA brackets are stream durations, not host-aligned kernel timing.

CPU validation: unittest discover -s tests -p 'test*trace*.py' ran 31 tests,
including actual fork isolation, repeated flush, collisions, staging failure
and retry, cleanup failure, ordering/duplicate rejection, and incomplete offline
report recovery. No GPU request was launched during repair or recovery.
