"""CPU-only, fail-closed validation and atomic publication of the VPR extension.

No model imports, training, prediction, or inference. Scratch arrays are memory
mapped; raw attempts are aligned one request at a time by build_dataset_v2.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

import collect_workload as collector
from build_dataset_v2 import align_attempt
from collection_safety import validate_extension
from dataset_utils import (ROW_METADATA, WORKLOAD, frozen_rows, load_dataset,
                           save_npz, validate_metadata)
from prompts.validate_workload import normalize

ROOT = Path(__file__).resolve().parent
VERSION_HASH = '84a11a010185ed5b4eaa01dd1d69e52380d5ce560d67fd204328986058dc14cc'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def workload_bytes(rows):
    return ''.join(json.dumps(r, sort_keys=True, ensure_ascii=False) + '\n' for r in rows).encode()


def check_identities(rows):
    for name, values in [('prompt IDs', [r['id'] for r in rows]),
                         ('normalized prompts', [normalize(r['prompt']) for r in rows]),
                         ('source identities', [(r['source'], r['source_id']) for r in rows])]:
        require(len(values) == len(set(values)), f'Duplicate {name}')


def check_arrays(data):
    n = len(data['X'])
    for key, shape, dtype in [('X', (n, 2, 2048), np.float16),
                              ('routing', (n, 3, 48, 8), np.uint8),
                              ('Y', (n, 48, 128), np.uint8)]:
        require(data[key].shape == shape and data[key].dtype == dtype,
                f'Invalid {key} shape/dtype')
    for start in range(0, n, 256):
        features = data['X'][start:start + 256]
        routes = data['routing'][start:start + 256]
        labels = data['Y'][start:start + 256]
        require(np.isfinite(features).all(), 'Nonfinite float16 features')
        require((routes < 128).all(), 'Invalid expert ID')
        # Independent union implementation, distinct from the builder's unique().
        expected = np.zeros(labels.shape, np.uint8)
        for position in range(3):
            np.put_along_axis(expected, routes[:, position].astype(np.intp), 1, axis=2)
        require(np.array_equal(labels, expected), 'Expert-union labels differ from routing')


def compatible(original, extension):
    for key in ('models', 'settings', 'software', 'instrumentation'):
        require(original[key] == extension[key], f'Incompatible {key}')
    # Explicitly audited CPU thread-count change; no arbitrary environment bypass.
    require(original['environment'] == {} and extension['environment'] == {'OMP_NUM_THREADS': '4'},
            'Unexpected collection environment difference')
    for key in ('build_dataset_v2.py', 'patches/speculator.patch', 'patches/worker.patch',
                'prompts/validate_workload.py'):
        require(original['code_sha256'][key] == extension['code_sha256'][key],
                f'Incompatible recorded code: {key}')
    for key in ('collect_workload.py', 'collection_safety.py'):
        require(collector.sha256(ROOT / key) == extension['code_sha256'][key],
                f'Current validation code differs from recorded extension: {key}')
    return {'environment': {'original': original['environment'], 'extension': extension['environment']},
            'collector_sha256': {name: c['code_sha256'] for name, c in
                                 [('original', original), ('extension', extension)]}}


def validate_run(directory, rows, tokenizer, expected_count):
    manifest = collector.read_sealed(directory / 'manifest.json')
    run = collector.Run(directory, rows, manifest['configuration'], resume=True)
    # recover validates sealed completions, all artifact/source hashes, tokenizer
    # input equality, execution positions, partial candidate tokens and prefill.
    run.recover(tokenizer)
    require(not run.invalid, f'Invalid attempts: {run.invalid}')
    require(len(run.completed) == expected_count, f'Unexpected completed count: {len(run.completed)}')
    checkpoint = collector.read_sealed(directory / 'checkpoint.json')
    require(run.completed == checkpoint['completed'], 'Checkpoint/recovered completions differ')
    markers = set(directory.glob('attempts/*/*/complete.json'))
    expected = {directory / p['path'] for p in run.completed.values()}
    require(markers == expected, 'Unknown or duplicate completion markers')
    attempts = set(directory.glob('attempts/*/*/attempt.json'))
    require({p.parent for p in attempts} == {p.parent for p in markers},
            'Incomplete/unmarked attempts present')
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, default=ROOT / 'experiments/workload_v2_full_500')
    parser.add_argument('--collection', type=Path, default=ROOT / 'experiments/vpr_overnight_20261106/collection')
    parser.add_argument('--output', type=Path, default=ROOT / 'experiments/vpr_merged_20261106_v1')
    args = parser.parse_args()
    require(not args.output.exists(), f'Refusing existing output: {args.output}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Partial work has no final path; exceptions preserve it for diagnosis.
    stage = Path(tempfile.mkdtemp(prefix='.' + args.output.name + '.partial-', dir=args.output.parent))
    print(f'Staging: {stage}', flush=True)
    require(not collector.verify_freeze(ROOT / 'prompts/workload_v2.provenance.json'), 'Original freeze failed')
    tokenizer = collector.load_tokenizer(ROOT / 'models/qwen3-target/tokenizer.json')
    extension_path = ROOT / 'prompts/workload_v4_overnight.jsonl'
    freeze_path = ROOT / 'prompts/workload_v4_overnight.provenance.json'
    extension, freeze, extension_report = validate_extension(extension_path, freeze_path, tokenizer)
    old_rows = frozen_rows()
    old_manifest = collector.read_sealed(args.original / 'manifest.json')
    new_manifest = collector.read_sealed(args.collection / 'manifest.json')
    require(old_manifest['configuration']['workload']['sha256'] == collector.sha256(WORKLOAD), 'Original workload mismatch')
    require(new_manifest['configuration']['workload']['sha256'] == collector.sha256(extension_path)
            and new_manifest['configuration']['workload']['freeze_sha256'] == collector.sha256(freeze_path),
            'Extension manifest workload/freeze mismatch')
    compatibility = compatible(old_manifest['configuration'], new_manifest['configuration'])
    print('Validating original sealed artifacts (500 requests)...', flush=True)
    old_run = validate_run(args.original, old_rows, tokenizer, 500)
    print('Validating overnight sealed artifacts (1113 requests)...', flush=True)
    new_run = validate_run(args.collection, extension, tokenizer, 1113)
    new_rows = [r for r in extension if r['id'] in new_run.completed]
    rows = old_rows + new_rows
    check_identities(rows)
    require(all(r['split'] == 'train' for r in new_rows), 'Nontraining extension')
    require(hashlib.sha256(workload_bytes(rows)).hexdigest() == VERSION_HASH, 'Versioned workload identity differs')
    (stage / 'workload.jsonl').write_bytes(workload_bytes(rows))
    original_path = args.original / 'eagle3_expert_demand_v2.npz'
    original_hash = collector.sha256(original_path)
    original = load_dataset(original_path)
    check_arrays(original)
    require(len(original['X']) == 36081 and set(original['prompt_ids']) == {r['id'] for r in old_rows},
            'Original dataset differs from expected population')
    old_provenance = json.loads(str(original['provenance_json']))
    counts = []
    for row in new_rows:
        completion = collector.read_sealed(args.collection / new_run.completed[row['id']]['path'])
        counts.append(completion['trace_validation']['full_verifications'])
    total = 36081 + sum(counts)
    # One file per field during construction; final format remains schema-3 NPZ.
    arrays = {}
    for key in ('X', 'Y', 'routing', *ROW_METADATA):
        dtype = original[key].dtype
        if dtype.kind == 'U':
            # Bound string metadata using workload and recorded identities, not
            # the original dataset's potentially narrower NumPy Unicode width.
            dtype = np.dtype('U256')
        arrays[key] = np.lib.format.open_memmap(stage / (key + '.npy'), mode='w+', dtype=dtype,
                                                shape=(total, *original[key].shape[1:]))
        arrays[key][:36081] = original[key]
    reports = []
    seen_requests = set()
    cursor = 0
    for index, row in enumerate(rows):
        run = old_run if index < 500 else new_run
        marker = run.directory / run.completed[row['id']]['path']
        completion = collector.read_sealed(marker)
        block, alignment = align_attempt(marker.parent)
        require(alignment['matched'] == completion['trace_validation']['full_verifications'], 'Aligned count mismatch')
        require(alignment['skipped']['terminal'] == 1 and
                alignment['skipped']['partial'] == completion['trace_validation']['partial_verifications'],
                'Unexpected alignment exclusion count')
        # Collector accepts floating features; enforce the actual capture schema
        # for every proposal, including terminal and partial ones.
        for path in (marker.parent / 'draft_traces').glob('*.npz'):
            with np.load(path, allow_pickle=False) as trace:
                require(trace['features'].dtype == np.float32, f'Unexpected raw feature dtype: {path}')
        for path in (marker.parent / 'raw_routing').glob('*.npz'):
            with np.load(path, allow_pickle=False) as trace:
                require(trace['routing'].dtype == np.uint8, f'Unexpected raw routing dtype: {path}')
        for key, value in {'prompt_ids': row['id'], 'splits': row['split'], 'categories': row['category'],
                           'topic_families': row['topic_family'], 'family_kinds': row['family_kind'],
                           'run_ids': run.manifest['run_id'], 'attempt_ids': marker.parent.name}.items():
            require(len(str(value)) <= 256, 'Metadata exceeds allocated string width')
            block[key] = np.repeat(value, len(block['X']))
        check_arrays(block)
        identities = set(block['request_ids'].tolist())
        require(len(identities) == 1 and not identities & seen_requests, 'Duplicate request identity')
        seen_requests.update(identities)
        require(all(len(str(v)) <= 256 for v in identities), 'Request ID too long')
        end = cursor + len(block['X'])
        if index < 500:
            # Compare by explicit prompt identity and preserved request boundary.
            indices = np.flatnonzero(original['prompt_ids'] == row['id'])
            require(np.array_equal(indices, np.arange(cursor, end)), 'Original request boundary/order mismatch')
            for key in block:
                require(np.array_equal(original[key][indices], block[key]), f'Original/raw mismatch: {row["id"]}/{key}')
        else:
            for key in arrays:
                arrays[key][cursor:end] = block[key]
        reports.append({'prompt_id': row['id'], 'split': row['split'], 'start': cursor, 'stop': end,
                        'request_id': next(iter(identities)), 'completion': str(marker),
                        'completion_sha256': collector.sha256(marker), **alignment})
        cursor = end
        if (index + 1) % 100 == 0:
            print(f'Aligned and checked {index + 1}/{len(rows)} requests; {cursor} passes', flush=True)
    require(cursor == total, 'Missing request boundaries')
    leakage = validate_metadata(arrays, rows)
    check_arrays(arrays)
    split_requests = dict(Counter(r['split'] for r in rows))
    require(split_requests == {'train': 1463, 'validation': 75, 'test': 75}, 'Unexpected split counts')
    report = {'schema_version': 3, 'workload_sha256': VERSION_HASH, 'completed_requests': len(rows),
              'aligned_passes': total, 'new_aligned_passes': sum(counts), 'original_aligned_passes': 36081,
              'split_requests': split_requests,
              'split_passes': {s: int((arrays['splits'] == s).sum()) for s in split_requests},
              'rejected_records': [], 'requests': reports, 'leakage_warnings': leakage,
              'extension_validation_warnings': extension_report['warnings'],
              'uncollected_candidate_ids': [r['id'] for r in extension if r['id'] not in new_run.completed],
              'compatibility': compatibility, 'original_dataset': str(original_path),
              'original_dataset_sha256': original_hash, 'original_provenance': old_provenance,
              'builder_sha256': collector.sha256(Path(__file__)),
              'metadata_validator_sha256': collector.sha256(ROOT / 'dataset_utils.py'),
              'extension_freeze_sha256': collector.sha256(freeze_path),
              'alignment_policy': old_provenance['alignment_policy'],
              'gap_policy': old_provenance['gap_policy'],
              'source_runs': [{'run_dir': str(r.directory), 'manifest_sha256': r.manifest_sha256,
                               'run_id': r.manifest['run_id'], 'completed_requests': len(r.completed)}
                              for r in (old_run, new_run)],
              'limitations': ['No shared causal execution ID in capture hooks; exact token/position alignment',
                              'Model weight identities are recorded file sizes/mtimes, not content hashes',
                              'Semantic independence is screened, not guaranteed; original family warnings retained']}
    arrays.update(schema_version=np.asarray(3), workload_sha256=np.asarray(VERSION_HASH),
                  workload_rows_json=np.asarray(workload_bytes(rows).decode()),
                  provenance_json=np.asarray(json.dumps(report, sort_keys=True)))
    for value in arrays.values():
        if isinstance(value, np.memmap):
            value.flush()
    dataset = stage / 'eagle3_expert_demand_v3.npz'
    save_npz(dataset, **arrays)
    # Independently reopen with the production loader and compare persisted
    # arrays in chunks, including every original metadata value and split.
    print('Reopening final NPZ through existing dataset loader...', flush=True)
    loaded = load_dataset(dataset)
    check_arrays(loaded)
    validate_metadata(loaded, rows)
    for key in ('X', 'Y', 'routing', *ROW_METADATA):
        for start in range(0, total, 512):
            require(np.array_equal(loaded[key][start:start+512], arrays[key][start:start+512]),
                    f'Persisted data mismatch: {key}')
        require(np.array_equal(loaded[key][:36081], original[key]), f'Original not preserved: {key}')
    require(collector.sha256(original_path) == original_hash, 'Original dataset changed during merge')
    for key in ('X', 'Y', 'routing', *ROW_METADATA):
        # These are only our scratch files; no source artifacts are removed.
        (stage / (key + '.npy')).unlink()
    report['dataset_sha256'] = collector.sha256(dataset)
    report['dataset_bytes'] = dataset.stat().st_size
    report['independent_reopen_validation'] = 'passed; all fields compared; original rows preserved'
    collector.write_json(stage / 'validation_report.json', report)
    collector.atomic_bytes(stage / 'original_provenance.json', str(original['provenance_json']).encode())
    collector.atomic_bytes(stage / 'extension.provenance.json', freeze_path.read_bytes())
    collector.sync_directory(stage)
    require(not args.output.exists(), 'Output appeared during merge')
    os.rename(stage, args.output)
    collector.sync_directory(args.output.parent)
    print(json.dumps({k: report[k] for k in ['completed_requests', 'aligned_passes', 'new_aligned_passes',
                                            'split_requests', 'split_passes', 'dataset_bytes']}, indent=2))
    print(f'Published: {args.output}', flush=True)


if __name__ == '__main__':
    main()
