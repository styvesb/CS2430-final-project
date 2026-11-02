# Manifest-aware offline dataset pipeline

These scripts operate on collected files and CPU arrays. They do not initialize
vLLM, load GPU models, or collect more prompts. Except for the predictor solver
changes documented below, the original Ridge settings,
feature dimensions, expert-union labels, capacities, replacement budgets, and
deterministic sorted-expert recency rule remain unchanged.

## Build from validated collection attempts

```bash
.venv/bin/python -B build_dataset_v2.py \
  --collection-dir experiments/FULL_COLLECTION_RUN \
  --output datasets/eagle3_expert_demand_v2.npz
```

This requires a validated completion for all 500 frozen v2 prompts. It verifies
the sealed run/checkpoint/completion metadata and raw/archive hashes using the
collector's existing validation functions, then joins the exact frozen workload
records. Incomplete attempts are never included. Invalid old completions are
reported and excluded; a valid retry may be used. Multiple valid successes for
one prompt (within or across supplied runs) are refused rather than arbitrarily
selected. More than one run may be supplied after `--collection-dir`, but their
model, inference, software, environment and instrumentation provenance must agree.
Runs with no completed requests contribute no data.

The frozen workload checksum must match every source run. New offline builder
code does not need to match the historical builder hash in a collection manifest:
the dataset records its own builder/validator hashes and the source manifest and
completion hashes in `provenance_json`. No source manifest is changed. Collection
resumes themselves still enforce the collector's strict code/config compatibility;
changing this builder makes old collection resumes incompatible. Start a new
approved collection run rather than rewriting historical provenance.

For the existing three-prompt pilot, partial coverage must be explicit:

```bash
.venv/bin/python -B build_dataset_v2.py \
  --collection-dir experiments/pilot_v2_3prompts_fix2 --allow-partial \
  --output experiments/pilot_v2_3prompts_fix2/prepared_dataset.npz
.venv/bin/python -B build_history.py \
  --dataset experiments/pilot_v2_3prompts_fix2/prepared_dataset.npz \
  --output experiments/pilot_v2_3prompts_fix2/prepared_dataset_with_history.npz
```

The provenance marks this dataset incomplete and lists the 497 missing prompts.
These output commands refuse to overwrite existing artifacts. Use new paths for
a rebuild. `--run-dir` remains available for historical single-attempt/raw-trace
alignment, but that path cannot invent workload assignments and is not accepted
by manifest-aware evaluation without the combined metadata.

## Format and ordering

The original arrays are retained: `X` is `(N, 2, 2048)` float16, `Y` is
`(N, 48, 128)` uint8, and `routing` is `(N, 3, 48, 8)` uint8. Metadata arrays of
length N include:

- `prompt_ids`, `splits`, `categories`, `topic_families`, `family_kinds`;
- `request_ids` (internal engine IDs), `run_ids`, `attempt_ids`;
- `pass_indices`, `draft_positions`, `target_positions`.

Rows follow frozen prompt order and then numerical verification order. Pass index
zero is the first verification after prefill. It counts every observed target
verification, including partial passes excluded from the original full-three-row
label definition. Thus retained indices `[0, 2]` expose a missing/excluded pass
instead of appearing adjacent. Final draft proposals without a later verification
are excluded and counted separately. These are the original alignment/label
semantics, with indexed matching instead of repeated scans of all target records.

`schema_version=3`, `workload_sha256`, and `provenance_json` are scalar fields.
Loaders reject missing metadata, unknown IDs/splits, modified frozen assignments,
request-to-prompt reuse, multiple attempts per prompt, and duplicate/out-of-order
positions or pass indices. Old request-only datasets do not silently fall back to
the former first-nine-request split. Historical reported results are unchanged;
they should not be compared as if produced under these new partitions.

## History and cache state

`build_history.py` preserves every source array and adds `history`,
`history_available`, and `history_gap`. History uses only the immediately previous
verification in the same prompt/run/attempt/request. The first retained row gets
zero history. A missing predecessor (including an excluded partial verification)
also gets zero history and an explicit gap flag. The next adjacent row can resume
normal history. Loading a history dataset checks the actual history values against
these links, preventing cross-request and future-label contamination.

All LRU variants reset at request boundaries and at gaps. Resetting across gaps
is a conservative simulation convention: the omitted pass leaves cache state
unknown. Both LRU and hybrid policies use the same segmentation and capacities.
The pilot has no gaps and therefore needs only three request-start resets. The
older token-level baseline still measures token-access hit rate; pass-level scripts
measure unique-demand recall before verification. Neither measures actual latency.

## Predictors and evaluation

Existing scripts accept `--dataset`, `--split validation|test`, and
`--strict-families`. The default evaluation split is now **validation**. All
frequency estimates, scalers and Ridge fits use **train only**. Select predictor
and replacement settings on validation; use `--split test` explicitly after those
choices are frozen. No script derives a split from engine request-ID order.

```bash
.venv/bin/python -B evaluate_frequency.py --dataset DATASET.npz
.venv/bin/python -B train_linear.py --dataset DATASET.npz
.venv/bin/python -B compare_predictors.py --dataset HISTORY_DATASET.npz
.venv/bin/python -B save_predictions.py --dataset HISTORY_DATASET.npz \
  --split validation --output datasets/combined_predictions_validation.npz
.venv/bin/python -B evaluate_lru_test.py --dataset DATASET.npz
.venv/bin/python -B evaluate_hybrid.py --dataset datasets/combined_predictions_validation.npz
```

Prediction export retains prompt/split/request/run/attempt IDs, pass order,
positions, workload checksum, and source provenance. Prediction files contain
only the requested evaluation split. Output overwrite is refused. The original
Ridge default alpha=100, feature standardization, feature combinations,
capacities 8/16/24/32, and hybrid replacement counts 0/2/4/8 are preserved.
`train_linear.py` and `compare_predictors.py` now explicitly use Cholesky instead of LSQR, sharing a
factorization across all expert outputs while retaining alpha=100, float32
features, train-only standardization, and the fitted intercept. A training-only
subset comparison checked numerical agreement before the change. The
prediction-export script still uses LSQR; it has not been migrated here.
`compare_predictors.py --predictor history|combined|draft` runs one predictor
per process; its default `all` retains the original three-way comparison.
`--alpha` selects a finite positive Ridge penalty (default 100), and `--output`
writes full-precision recall, integer hit counts, and fit times to a new JSON file.
JSON metrics also include per-layer recall and hit/demand counts for each K,
plus an equal-layer macro average; the existing micro recall remains unchanged.
Use validation recall@16 to select sweep settings; never select on test metrics.
Separate feature copies are released before fitting the combined predictor to
reduce memory use without changing inputs or metrics.
`benchmark_ridge_inference.py` measures batch-size-1 CPU projection latency for
the selected draft (alpha=10000) and combined (alpha=30000) heads. It compares
full, grouped, and per-layer projections with shared coefficient views, checks
score agreement, and reports preprocessing separately. Launch it with the three
documented thread limits set to 4; training and loading are excluded from the
projection timers. These Mac CPU timings do not represent L40S GPU inference.
Pilot arrays and tiny synthetic software fixtures were tested here; no predictor
experiment on the full workload was run during initial pipeline development.

## Leakage limits and strict mode

Declared semantic families must stay in one split, even across categories; known
violations are errors. Every row's assignment is also checked against frozen v2,
so accidental per-pass splitting or reassignment cannot pass. The builder refuses
duplicate successful attempts rather than letting repeats straddle splits.

V2 public families are dataset names, not audited semantic clusters, and related
multilingual task templates remain unresolved. These risks emit warnings, and
`--strict-families` refuses such data for a leakage-controlled final analysis.
The pipeline does not silently regroup, reassign or drop frozen prompts. An
audited family mapping and a versioned workload decision remain necessary before
claiming semantic leakage has been eliminated. Lexical screening in the frozen
workload validator cannot certify paraphrase or translation independence.

## CPU regression tests

```bash
.venv/bin/python -B -m unittest discover -s tests -p 'test_*.py' -v
```

Tests cover exact pilot-array reproduction (217 rows), frozen metadata/splits,
duplicate/ambiguous attempts, valid retries after corrupt attempts, explicit partial
collection handling, partial-pass alignment gaps, history isolation, cold caches
after gaps, train-only scaler/model fitting, prediction metadata propagation, and
CLI compatibility. A real Ridge fit is smoke-tested on six synthetic rows only.
Pilot tests skip explicitly when the local ignored fixture is absent; they ran in
this workspace. No live collection, GPU model initialization or inference is used.
