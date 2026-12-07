Validation and merge completed on 2026-11-06 using CPU only. No model training,
predictor evaluation, GPU inference, installed instrumentation changes, commits,
or pushes were performed.

All 1,113 overnight requests passed validation. No records were rejected or
found incomplete, corrupted, duplicated, or inconsistent with their sealed
provenance. The source workload contains 1,175 candidates; its 62 uncollected
candidates are explicitly listed in the merge report and are not failed records.

| Population | Requests | Aligned passes |
| --- | ---: | ---: |
| Original | 500 | 36,081 |
| New training data | 1,113 | 78,091 |
| Merged | 1,613 | 114,172 |
| Merged train | 1,463 | 103,388 |
| Merged validation | 75 | 5,409 |
| Merged test | 75 | 5,375 |

Validation covered sealed manifests/checkpoints/completions, metadata and raw
trace hashes, original captured-source hashes, complete trace inventories,
request mappings, prefill tokenization, strictly ordered verification positions,
and exact candidate-token correspondence. There were zero partial passes and
1,113 terminal unverified proposals in the new data; terminal proposals are
excluded under the existing alignment policy, not rejected training records.
All 158,408 overnight capture files map uniquely to completed requests, with
zero missing/unassigned captures or orphan attempt directories. The original
73,162 capture files also passed this inventory coverage check.

All 1,175 candidate prompts were independently reconstructed from their hashed
local Arrow source rows. Prompt IDs, normalized exact prompt identities, source
identities, and internal request IDs are unique across the selected original
and new requests. All new requests are training-only. Existing topic-family
checks pass. Features are finite before and after float16 conversion; expert
IDs are in `[0,128)`. An independent scatter-based union implementation verifies
all labels from all three routing positions.

Models, gamma=2 settings, software versions, and every capture-hook hash match
the original collection. The explicitly accepted environment difference is
`OMP_NUM_THREADS=4` versus an empty recorded environment. Collector changes
implement workload-extension and budget controls; recorded code identities are
retained in the report. Frozen v2 and extension provenance hashes were checked,
including local source snapshots. No frozen workload check was bypassed.

The original dataset and provenance remain unchanged at
`experiments/workload_v2_full_500/`. Every original feature, label, routing value,
request identity, position, pass index, and split was compared against both its
raw aligned request and the persisted merged data. Its NPZ SHA-256 remains
`87f1a2f52cad332c21527d6b3b372210c4a871d95104abb9381e7e088d26b1ae`.

The published directory is `experiments/vpr_merged_20261106_v1/`:

| File | Bytes |
| --- | ---: |
| `eagle3_expert_demand_v3.npz` | 907,115,537 |
| `workload.jsonl` | 1,768,989 |
| `validation_report.json` | 1,253,442 |
| `original_provenance.json` | 185,849 |
| `extension.provenance.json` | 1,897 |
| Total | 910,325,714 |

NPZ SHA-256:
`fea5ca292b0ef5ff739a639d7083ddc09ad91b3105adaca0e5c4c90ba779daac`.

The existing schema-3 compressed NPZ format is preserved: per pass,
`X: float16 (2,2048)`, `routing: uint8 (3,48,8)`, and `Y: uint8 (48,128)`.
Request/proposal metadata and original split assignments remain attached to
every pass. The explicit merged workload hash is
`84a11a010185ed5b4eaa01dd1d69e52380d5ce560d67fd204328986058dc14cc`.
The loader accepts this registered version only when its embedded workload
bytes match the hash and preserve the original rows plus training-only additions.
Derived metadata subsets retain the versioned workload.

`dataset_utils.load_dataset` and `split_masks`, used by the existing shared
Ridge scripts, read the merged data successfully. Its numeric arrays and metadata
can also support a future MLP trainer. No trainer was run. The specialized
`prediction/export_draft_ridge.py` remains restricted to its original frozen v2 workload
and historical validation target; migrating that exporter is outside this task.
The final NPZ uses the existing eager loader; only construction scratch arrays
are memory-mapped. Construction processes one raw request at a time, keeps one
original dataset copy, and avoids a concatenated in-memory merged copy. All
outputs are validated inside a private staging directory before atomic directory
publication. Existing output paths are refused.

Remaining limitations are explicit: public semantic families are not fully
audited, and original multilingual templates may be related across held-out
splits. Overnight similarity/family screening cannot prove semantic independence.
Capture hooks have no shared causal execution ID, so validation retains the
original exact token/position alignment policy. Recorded model weight identity
uses file sizes/mtimes rather than full weight-content hashes. No additional
provenance or alignment inconsistency was found.

The validation-only CPU suite passed **62 tests**, including existing workload,
collector recovery, dataset metadata/alignment, and local pilot regressions,
plus nine focused merge tests. Training/evaluation tests were explicitly
excluded. Source reconstruction/inventory audits and production-loader reopen
checks also passed. `git diff --check` and Python compilation passed.

Commands executed from `/home/ubuntu/cs2430-project`:

```bash
.venv/bin/python scripts/validate_vpr_sources.py --output experiments/vpr_source_inventory_validation_20261106_v1.json
.venv/bin/python -u merge_vpr_dataset.py > experiments/vpr_merge_20261106_v1.log 2>&1
.venv/bin/python scripts/test_vpr_merge_cpu.py (since removed; the same tests are in tests/) > experiments/vpr_merge_cpu_tests_20261106.log 2>&1
git diff --check
.venv/bin/python -m py_compile merge_vpr_dataset.py dataset_utils.py scripts/validate_vpr_sources.py scripts/test_vpr_merge_cpu.py tests/test_vpr_merge.py
```

To reproduce without overwriting any artifact, choose fresh output paths:

```bash
.venv/bin/python scripts/validate_vpr_sources.py --output experiments/vpr_source_inventory_validation_reproduced_v1.json
.venv/bin/python -u merge_vpr_dataset.py --output experiments/vpr_merged_20261106_reproduced_v1
.venv/bin/python scripts/test_vpr_merge_cpu.py
```

A standalone read/validation through the current production loader is:

```bash
.venv/bin/python -c 'from dataset_utils import load_dataset, split_masks; from merge_vpr_dataset import check_arrays; d=load_dataset("experiments/vpr_merged_20261106_v1/eagle3_expert_demand_v3.npz"); check_arrays(d); print(d["X"].shape, [(s, len(set(d["prompt_ids"][d["splits"] == s]))) for s in ("train", "validation", "test")]); split_masks(d)'
```

Machine-readable reports are the published `validation_report.json`,
`experiments/vpr_source_inventory_validation_20261106_v1.json`, and
`experiments/vpr_merged_reopen_20261106_v1.json`. Logs are listed in the commands.

Files changed by this task: `dataset_utils.py` (modified),
`merge_vpr_dataset.py`, `scripts/test_vpr_merge_cpu.py`,
`scripts/validate_vpr_sources.py`, `tests/test_vpr_merge.py`, and this report
(new). Generated artifacts remain under ignored `experiments/`. Existing
uncommitted collector, workload, launcher, and trace-viewer work was preserved.
The complete final short Git status is saved in
`experiments/vpr_merge_git_status_20261106_v1.txt`; no files were staged or committed.
