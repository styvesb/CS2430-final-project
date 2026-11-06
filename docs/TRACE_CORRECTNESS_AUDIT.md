# Offline correctness audit: 20261106T024604.562603Z

No models or GPU requests were executed. Inputs were the recovered JSONL,
Markdown report, summary, and pinned runtime source.

## Classification and source evidence

The accepted-prefix violation is an instrumentation/validator interpretation
error involving legitimate scheduler placeholders. It does not demonstrate an
inference-semantics error. In worker/gpu/spec_decode/utils.py,
DraftTokensHandler.set_draft_tokens omits CPU copying without structured-output
requests; get_draft_tokens returns -1 placeholders in that case. Scheduler
update_draft_token_ids propagates those values through request.spec_token_ids;
schedule transfers them to scheduled_spec_decode_tokens. The worker's
combine_sampled_and_draft_tokens uses req_states.draft_tokens for real input
values. The recorded target.inputs observe those actual IDs and positions.
Scheduler tokens.decision nevertheless derives accepted_prefix and rejection
values from scheduled_spec_decode_tokens, making its token-valued fields wrong.
Counts derive from sampled output length; they remain interpretable.

Producer prefix for every event below:
8242-711037642d134137928e7d3bcd64efed:
Request/pass prefix: vpr-smoke-001-897fc4ae/pass
Proposal prefix: bcadf8d531b14998882cea7c09d2208f:1:

| Pass | Actual positions / IDs | Generated draft for later pass | Ridge consumer | Decision / emission |
| --- | --- | --- | --- | --- |
| 1 | 0..4 / 785,6722,315,9625,374 | 6722,315; no identity (prefill) | none | sample/emit 12095 |
| 2 | 5..7 / 12095,6722,315 | proposal 1: 12095,374 at 7,8 | none | reject draft 6722; replace/emit 13 |
| 3 | 6..8 / 13,12095,374 | proposal 2: 6722,315 at 8,9 | proposal 1 | reject draft 12095; replace/emit 576 |
| 4 | 7..9 / 576,6722,315 | proposal 3: 6722,315 at 11,12 | proposal 2 | accept 6722,315; bonus 279; emit only 6722 after stop |

Prefill draft -> pass2 linkage is inferred from identical tokens and contiguous
positions, not a published identity. Other consumer relationships are explicit.
Proposal 3 is published and predicted but has no captured consumer. Its
non-consumption beyond the capture cannot be proven.

## Key recorded evidence

| Event suffix | Host monotonic ns | Meaning | Pass / proposal |
| --- | --- | --- | --- |
| 98439 | 3693950806754 | prefill draft 6722,315 | origin 1 / none |
| 98443 | 3693951414633 | scheduled -1,-1 | 2 / none |
| 98445 | 3693957792534 | actual input 12095,6722,315 | 2 / none |
| 160138 | 3697205351440 | proposal 1 publication | origin 2 / 1 |
| 160146 | 3697211248357 | Ridge publication | origin 2 / 1 |
| 160150 | 3697212178822 | scheduler propagates identity 1 | 3 / 1 |
| 160152 | 3697213530248 | actual input 13,12095,374; positions 6,7,8 | 3 / 1 |
| 160155 | 3697213887165 | Ridge consumption | consumer 3 / 1 |
| 235378 | 3701085237992 | proposal 2 publication | origin 3 / 2 |
| 235386 | 3701089972293 | Ridge publication | origin 3 / 2 |
| 235390 | 3701090856936 | scheduler propagates identity 2 | 4 / 2 |
| 235392 | 3701092147648 | actual input 576,6722,315; positions 7,8,9 | 4 / 2 |
| 235395 | 3701092501045 | Ridge consumption | consumer 4 / 2 |
| 308612 | 3704854864378 | Ridge publication for proposal 3 | origin 4 / 3 |
| 308614 | 3704855448336 | placeholders -1,-1 versus sampled 6722,315,279 | 4 / 2 |
| 308615 | 3704855492878 | emitted 6722, stopped=true | 4 / 2 |

Event 308614 UTC is 2026-11-06T02:55:27.028789+00:00 (see JSONL for
authoritative timestamp). The compact report includes exact UTC and IDs for all
causal events, not only this selection. No events were fabricated or rewritten.

## Report and validation changes

Validator and detailed report resolve only all--1 scheduler decisions with an
earlier same-producer, same-pass, same-proposal, contiguous-position target input
of the expected length. Original payloads remain intact. Real sampled-prefix
mismatches still violate validation. Proposal consumption also checks published
positions and publication time. Legacy publications without positions cannot
support that additional check.

Recording chronology differs from computation order: target sampling precedes
drafting, while scheduler tokens.decision records the result after drafting.
The compact report states that distinction. Last captured residency is no longer
called final in the detailed report. The compact report retains every causal
boundary and links interpretation to input evidence without repeating hundreds
of thousands of low-level rows. Cache and CUDA events remain in JSONL.
No measured physical DMA bandwidth or critical-path stall is inferred from host
brackets. Snapshot/completion timestamps are observations, not physical completion
times. Counts and rankings alone do not prove latency benefit.

The original 313425 events, raw producer, old report and recovery_summary.json
are preserved. Updated outputs are execution_report.audit.md and
validation_audit.json in offline_recovery/. The old summary retains the earlier
validator result for provenance. Missing frontend and final worker boundaries
remain gaps. Four tokens emitted decode to ` Paris. The capital`; full frontend
completion and duration are unavailable. Worker receipt-to-last-emission is
16149.322037 ms including tracing overhead.

CPU validation: `OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
.venv-residency/bin/python -m unittest discover -s tests -p 'test*trace*.py' -q`
passed 37 tests. `git diff --check` passed. The actual recovered data revalidated
with zero violations, six gaps and one uncertainty. The six gaps include two
redundant missing-boundary findings for submission/completion; they do not denote
six independent missing artifacts. No algorithm or submodule changes were made.
