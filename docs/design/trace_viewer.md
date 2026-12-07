# Local recovered trace viewer

The viewer uses only Python's standard library. It never imports torch/vLLM,
loads models, or contacts external services. The server binds to loopback only.
The JSONL source and all existing reports/summary files remain untouched. A
separate, disposable SQLite index holds metadata, summaries and byte offsets;
full payloads are fetched directly from the original JSONL on demand.

## Start on the EC2 instance

From `/home/ubuntu/cs2430-project`:

```bash
.venv-residency/bin/python -m residency.trace_viewer \
  --trace experiments/execution_traces/20261106T024604.562603Z/offline_recovery/execution_trace.jsonl \
  --port 8765
```

First launch builds the index; subsequent launches reuse it after checking the
source path, size and modification time. For this trace the index is about
337 MB and contains 313425 events. Choose another index path with `--index PATH`
if desired. A stale index is rejected; choose a new index path rather than
changing the trace. Failed builds retain a `.partial` staging file and never
publish an incomplete index. Stop the server with Ctrl-C.

## Open from your laptop

Keep the server running on EC2. In a terminal on your laptop, replace the key
path and host with your normal EC2 SSH credentials:

```bash
ssh -i /path/to/aws-key.pem -N \
  -L 8765:127.0.0.1:8765 ubuntu@EC2_PUBLIC_DNS_OR_IP
```

Open **http://127.0.0.1:8765** in your laptop browser. If laptop port 8765 is
occupied, use `-L 8766:127.0.0.1:8765` and open http://127.0.0.1:8766 instead.
No EC2 security-group HTTP port or public web service is needed. Keep the tunnel
terminal open. Use the same host/proxy options as your existing SSH connection
if the instance is reached through a bastion or private network.

## Navigation

- The timeline spans the complete recorded sequence, with ticks at the four
  target-input boundaries. Click anywhere or enter a sequence number. Previous
  and Next fetch bounded pages (50/100/250 records); no full browser-side trace.
- Filters combine with AND. Exact type, pass, origin, consumer, layer, proposal,
  expert, position, slot, transfer, producer and operation IDs are accepted.
  Suggestions are capped at 150 frequent values per field; any exact value can
  still be entered. Clear filters to browse the entire trace.
- Quick buttons find EAGLE proposals, Ridge publications/consumptions, routing,
  decisions, emissions, cache transitions, transfers and expert execution.
  Event types outside those shortcuts remain available by exact type or search.
- The 48-layer overview follows the selected pass/origin/consumer and links
  each layer to its events. Its counts are event counts, not unique experts.
- Open an event to inspect its complete original payload. Ridge publications
  display all 48 top-8 score rows. Router events show full token positions and
  selected experts. Decision events show a separately labeled interpretation
  resolving scheduler placeholders against earlier same-pass target inputs.
  Original event JSON is never changed.
- Causal navigation follows explicit operation/parent, proposal, transfer and
  target-pass IDs. Dependency references are linked when they are recorded event
  IDs; unresolved references remain labeled. These related-event filters are
  not assertions that every related event caused every other one.
- Filter state and page position are recorded in the URL hash for bookmarking.

## Timing and completeness

This recovery has no frontend submission/completion or run/final worker
metadata. Request-relative timestamps are therefore **unavailable**. The viewer
shows recorded UTC, host monotonic ns, and a separate elapsed interval from the
first observation when the clock domain is shared. That interval is not request
latency. For unaligned clocks it is suppressed. Sequence follows the merged
producer/causal ordering; cross-domain order is presentation only.

CUDA elapsed durations are displayed as stream brackets, never as absolute GPU
timestamps. Nested host brackets must not be summed. Computation order differs
from observation order: scheduler acceptance recording follows draft generation,
although target sampling computation precedes it. No inferred GPU timeline is
fabricated. The source JSONL preserves every event ID, timestamp and payload.

The existing trace's scheduler -1 proposals are placeholders; the detail pane
retains those raw values and separately shows the justified interpretation.
See [execution_tracing.md](execution_tracing.md) ("Recovery of the first GPU trace") for the validation of that trace.

## Scope and limits

Search is case-insensitive SQL substring matching over event IDs, types, and
bounded indexed summaries (700 characters), not full-payload text search.
Full payloads remain accessible for every event. Expert membership includes
primary IDs and nested router selections; position membership includes input
and router absolute positions plus primary verification_position values (draft
values may be ordinals). Combined membership filters can match different rows
in one event. Slot filters match the primary slot field; complete snapshots
include other slots only in the full payload. Ridge expert rankings are shown
in the publication payload, rather than treated as actual routing membership.
Transfer IDs are producer-local: combine with producer to disambiguate them.
The original event JSON supplies any fields not represented by an index filter.

The default server is unauthenticated and intended for localhost/SSH use only.
There are no mutation endpoints. No browser-level visual automation was
available in this environment; JavaScript syntax, backend behavior, HTTP serving,
and the real dataset queries were tested on CPU.

CPU checks on the recovered dataset are saved in
`offline_recovery/viewer_cpu_checks.json`. Observed first/last pages were about
1 ms, pass/layer filtering 3 ms, summary search 5 ms, and the 48-layer aggregate
305 ms; these are local observations, not guarantees under load.

## Simple View (default)

Open http://127.0.0.1:8765/ for Simple View. The original interface is now
**Advanced View**, at http://127.0.0.1:8765/advanced. Both share the same source,
read-only HTTP server and offset index. The index schema now includes request
IDs; the new default is `execution_trace.viewer-v2.sqlite`. The prior v1 index
is preserved. Restart using the same server command above to use the new view.

Select a request, target pass and dynamically discovered layer. Simple View
shows the incoming proposal's earlier EAGLE origin, feature availability and
Ridge publication, actual consumption, Qwen input/forward boundaries, decisions,
routing and rankings. Prefill has no incoming draft; its outgoing draft appears
when inspecting its later consumer. When an identity is absent, an earlier
matching draft/target-start relationship is explicitly labeled inferred.
Feature capture enqueue is not CPU feature availability; ranking publication
is separate from the end of Ridge projection. Low-level brackets omitted from
the default timeline remain in Advanced View and original records.

Layer routing compares each observed position's experts with the incoming
proposal's ranking. Missing Ridge observations (including demand-only modes)
remain unavailable. The pass selector lists recorded target inputs, including
prefill; it does not synthesize passes from missing input events.

Transfers group by producer plus transfer ID across the request and selected
layer, retaining groups active in the selected pass. Their table distinguishes
host enqueue, observed completion, observed READY, first demand, and recorded
compute dependencies. It cannot report exact physical GPU copy start/completion
or actual stall duration unless those observations exist. READY-at-demand and
readiness-before-demand are separate from readiness-before-acquire; a transfer
that completed only after demand is not called an on-time prefetch.

Cache buttons open the first captured state, actual layer-entry snapshot and
last observation before exit. The last is explicitly not an exit-state
measurement. The expandable cache timeline pages 50 observations at a time and
can span the entire request. It includes loads, evictions, reservations,
submissions, completion/readiness and snapshots; routine reader bookkeeping is
left in Advanced View. Deltas compare the immediately preceding same-producer
cache observation, including observations outside the selected filter, and
compare state/ownership/generation rather than repeating reader metadata. Each
record opens the complete captured slot set, separated by state with slot IDs
and predecessor indicators. These are discrete observations, not continuous
knowledge of physically resident and ready bytes.

The request/layer catalog and passes are discovered from the index without a
150-item suggestion cap. No fixed request ID, pass count, layer count or cache
capacity is used in Simple View. Cross-domain/missing timestamps suppress
inferred intervals. Future request ID aliases must be selected as recorded;
external frontend IDs and suffixed worker IDs are not silently merged.

Validation after simplification: CPU tests cover pass correlation and inferred
prefill linkage, clock ordering, routing/ranking extraction, transfer grouping,
cache deltas, multiple requests/configurations, incomplete traces and both HTTP
views. The real recovered trace is tested for all four passes, with routing
checks at layers 0, 24 and 47. Live Simple View requests took about 270–300 ms
and returned 55–72 KB on this instance; Advanced View still pages the entire
313425-event trace. Browser visual automation remains unavailable.

Final CPU validation for Simple View: 54 trace tests passed, including primary
recovered-data tests; JavaScript syntax checks passed for both interfaces. Live
HTTP checks covered both pages, all four Simple View pass summaries, the cache
observation endpoint and Advanced View's final page. Existing trace artifacts,
including the old index, remain intact. Only a separate v2 index was added.
