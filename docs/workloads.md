# Frozen research workloads

Run these commands from the repository root using `.venv`. They only read local
JSON and tokenizer files; they never load weights, import vLLM, or use the GPU.

```bash
.venv/bin/python -B prompts/validate_workload.py prompts/workload_v2.jsonl \
  --freeze prompts/workload_v2.provenance.json
.venv/bin/python -B prompts/build_workload_v2.py --check
sha256sum -c prompts/workload_v2.sha256
.venv/bin/python -B -m unittest discover -s tests -p 'test_workload.py' -v
```

The validator returns nonzero on errors. Warnings remain visible in its JSON
report; `--strict-warnings` also returns nonzero on warnings. A structurally valid
manifest is **not** a certification of semantic independence or prompt quality.
Run the freeze check as well as validation when preparing a collection.

## Version 2 derivation

The inputs are the frozen local `public_workload_v1.jsonl`,
`custom_workload_v1.jsonl`, and their existing combined `workload_v1.jsonl`.
No v1 file was changed. V2 keeps all 500 IDs, source identities, categories,
splits, tasks, and 128-token output budgets. It changes only the text of the 40
`long_context` records and adds provenance and family classification metadata.
The combined order remains public records followed by custom records.

| Category | Count | Train | Validation | Test |
|---|---:|---:|---:|---:|
| General | 150 | 102 | 30 | 18 |
| Math | 100 | 74 | 10 | 16 |
| Coding | 100 | 68 | 14 | 18 |
| Reasoning | 50 | 36 | 6 | 8 |
| Long context | 40 | 32 | 4 | 4 |
| Multilingual | 30 | 20 | 5 | 5 |
| Related requests | 30 | 18 | 6 | 6 |
| Total | 500 | 350 | 75 | 75 |

`long_context_v2.py` contains hand-written, explicitly synthetic qualitative
dossiers for all ten original case families. Each covers record definitions,
operational mechanisms, confounders, accessibility or distribution, existing
data sources, and the decision facing the organization. These are fictional
prompt materials, not experimental observations. Original numeric facts,
evaluation notes, final questions, and evidence-use instructions remain intact.
An ordered evidence-review protocol is appended one whole paragraph at a time
until each prompt reaches at least 1,400 tokens. No text is repeated to fill a
quota and no paragraph is cut mid-sentence. Every original question remains at
the end. This deliberately changes the workload's context-length distribution;
it is a dossier comprehension task, not a natural long-document benchmark.
The common review protocol also introduces shared language across cases.

Token counts use the local Qwen `tokenizer.json`, hashed in the provenance file,
with `tokenizers==0.23.3`, no padding, no truncation, no chat template, and
`add_special_tokens=False`. This matches the current collector's raw prompt
interface. The validator enforces:

```text
input_tokens + max_tokens + 2 speculative tokens + 16 safety tokens <= 2048
1400 <= long_context input_tokens <= 1800
```

The configured 2,048-token collector limit is the governing limit, even if the
model supports a larger window. A later move to chat formatting must revalidate
the actually rendered input and record the template and thinking-mode policy.
The safety reserve is not a substitute for counting an arbitrary chat template.
Output truncation is still possible at 128 tokens; collection must record finish
reasons. This phase does not alter the collector.

The generation script performs no sampling or downloads. It refuses to overwrite
any of its six frozen outputs. `--check` regenerates them in memory and verifies
byte identity. `--output-dir /tmp/workload-v2-rebuild` can create an independent
copy in an empty directory. Checksum paths are relative to the repository root.
The provenance includes hashes of v1 inputs, generator, validator, dossier source,
tokenizer, v2 components, combined workload, and validation report. The SHA-256
sidecar additionally covers provenance itself. Changing frozen content or code
requires a new version, rather than silently updating its checksum.

The upstream public dataset revisions were not recorded when v1 was created.
V2 explicitly records this limitation instead of inventing revisions. Exact
reproduction uses the hashed local snapshots; it does not rerun the network-based
v1 sampler. Original dataset names, source IDs, configurations, and train-split
selection remain traceable, but reconstructing the upstream snapshots is not
guaranteed.

## Validation and remaining review risks

The validator checks nonempty typed fields, allowed categories and splits,
portable unique IDs, source identity uniqueness, exact composition, positive
integer token budgets, prompt length, Unicode-normalized duplicates, and global
declared topic-family separation (including families shared across categories).
It also screens cross-split five-word-shingle Jaccard similarity at 0.65.
Length summaries use sorted nearest-rank indices `round((n - 1) * q)` for
percentiles. Full measured summaries are in `workload_v2.validation.json`.

Public `topic_family` fields are source dataset names, not semantic clusters;
`family_kind=source` makes that limitation explicit and emits warnings. Assigning
each public prompt a unique family would hide rather than resolve this issue.
Custom families use `family_kind=topic` and remain confined to one split. This
does not rule out related tasks across different declared families, including
public/custom overlap. Language-held-out multilingual groups contain recurring
themes and task structures across languages. Lexical checks cannot detect all
paraphrases or translations. These require human semantic grouping and a future
version if reassignment is necessary; the 350/75/75 split was preserved here.

The current scan finds no cross-split pairs above the lexical threshold and no
normalized exact duplicates. Ten very short public inputs trigger review
warnings, which do not imply they are invalid tasks. Additional public quality
issues remain, including `alpaca_021207` (asks for a US state for Toronto),
`alpaca_023190` (describes stock data without supplying it), and `alpaca_024966`
(supplies an article title rather than article text). These public prompts were
preserved to avoid expanding this phase's text revisions beyond the requested
40 cases. They should be reviewed before treating v2 as a final leakage-controlled
research benchmark. Validation and test custom long-context coverage remains
only four prompts, from one case family each, limiting subgroup conclusions.
