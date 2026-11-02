from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
import argparse
import json
import numpy as np
from dataset_utils import WORKLOAD, frozen_rows, save_npz, validate_metadata


def load_records(directory, prefix):
    records = {}
    for path in sorted(Path(directory).glob('*.npz')):
        if not path.stem.startswith(prefix) or len(path.stem.removeprefix(prefix)) != 32:
            continue
        with np.load(path, allow_pickle=False) as d:
            ids, positions = d['request_ids'], d['token_starts']
            if len(ids) != 1 or len(positions) != 1:
                raise ValueError('Only one request per trace is supported')
            key = (str(ids[0]), int(positions[0]))
            if key in records:
                raise ValueError(f'Duplicate key: {key}')
            records[key] = {k: d[k].copy() for k in d.files}
    return records


def align_attempt(directory):
    """Keep original next-position/token alignment and expert-union labels."""
    drafts = load_records(Path(directory) / 'draft_traces', 'draft_')
    routes = load_records(Path(directory) / 'raw_routing', 'step_')
    positions = defaultdict(list)
    for request, position in sorted(routes):
        positions[request].append(position)
    names = ('X', 'Y', 'routing', 'request_ids', 'pass_indices', 'draft_positions', 'target_positions')
    output = {name: [] for name in names}
    skipped = {'terminal': 0, 'partial': 0}
    used = set()
    for key in sorted(drafts):
        request, position = key
        sequence = positions[request]
        index = bisect_right(sequence, position)
        if index == len(sequence):
            skipped['terminal'] += 1
            continue
        next_key = (request, sequence[index])
        if next_key in used:
            raise ValueError(f'Target verification reused: {next_key}')
        used.add(next_key)
        draft, route = drafts[key], routes[next_key]
        routing, tokens = route['routing'], route['input_ids']
        if routing.shape[0] != 3:
            skipped['partial'] += 1
            continue
        if not np.array_equal(draft['draft_tokens'][0], tokens[1:3]):
            raise ValueError(f'Token mismatch: {key} -> {next_key}')
        features = draft['features'][0]
        if (features.shape != (2, 2048) or not np.isfinite(features).all()
                or routing.shape != (3, 48, 8) or not ((routing >= 0) & (routing < 128)).all()):
            raise ValueError(f'Invalid feature/routing shape or values: {key}')
        labels = np.zeros((48, 128), dtype=np.uint8)
        for layer in range(48):
            labels[layer, np.unique(routing[:, layer, :])] = 1
        values = (features.astype(np.float16), labels, routing.astype(np.uint8), request,
                  index - 1, position, next_key[1])
        for name, value in zip(names, values):
            output[name].append(value)
    if not output['X']:
        raise ValueError('No matching verification passes found')
    arrays = {name: np.asarray(values) for name, values in output.items()}
    return arrays, {'draft_traces': len(drafts), 'target_traces': len(routes),
                    'matched': len(arrays['X']), 'skipped': skipped}


def combine_collections(directories, *, allow_partial=False, strict_families=False):
    # Validate offline against recorded configurations, not today's collector hash.
    import collect_workload as collector
    rows = frozen_rows()
    tokenizer = collector.load_tokenizer(collector.ROOT / 'models/qwen3-target/tokenizer.json')
    freeze = collector.ROOT / 'prompts/workload_v2.provenance.json'
    if collector.verify_freeze(freeze):
        raise ValueError('Frozen workload provenance checks failed')
    workload_hash = collector.sha256(WORKLOAD)
    completed, source_runs = {}, []
    settings = None
    for directory in directories:
        directory = Path(directory).resolve()
        manifest = collector.read_sealed(directory / 'manifest.json')
        config = manifest['configuration']
        if config['workload']['sha256'] != workload_hash:
            raise ValueError('Collection workload differs from frozen v2')
        comparable = {k: config[k] for k in ('models', 'settings', 'software', 'environment', 'instrumentation')}
        run = collector.Run(directory, rows, config, resume=True)
        run.recover(tokenizer)
        if run.completed:
            if settings is not None and comparable != settings:
                raise ValueError('Collection runs have incompatible inference/provenance settings')
            settings = comparable
        for prompt_id, pointer in run.completed.items():
            if prompt_id in completed:
                raise ValueError(f'Multiple completed attempts/runs for prompt: {prompt_id}')
            completed[prompt_id] = (run, directory / pointer['path'])
        source_runs.append({'run_dir': str(directory), 'manifest_sha256': run.manifest_sha256,
                            'run_id': manifest['run_id'], 'completed_requests': len(run.completed),
                            'excluded_invalid_attempts': run.invalid})
    missing = [row['id'] for row in rows if row['id'] not in completed]
    if missing and not allow_partial:
        raise ValueError(f'Incomplete collection: {len(missing)} prompts missing; use --allow-partial for pilot checks')
    blocks, reports = [], []
    for row in rows:
        if row['id'] not in completed:
            continue
        run, marker = completed[row['id']]
        arrays, report = align_attempt(marker.parent)
        completion = collector.read_sealed(marker)
        if report['matched'] != completion['trace_validation']['full_verifications']:
            raise ValueError('Aligned count differs from validated completion')
        for name, value in {'prompt_ids': row['id'], 'splits': row['split'],
                            'categories': row['category'], 'topic_families': row['topic_family'],
                            'family_kinds': row['family_kind'], 'run_ids': run.manifest['run_id'],
                            'attempt_ids': marker.parent.name}.items():
            arrays[name] = np.repeat(value, len(arrays['X']))
        blocks.append(arrays)
        reports.append({'prompt_id': row['id'], 'completion': str(marker),
                        'completion_sha256': collector.sha256(marker), **report})
    if not blocks:
        raise ValueError('No validated completed requests')
    combined = {name: np.concatenate([block[name] for block in blocks]) for name in blocks[0]}
    combined['workload_sha256'] = np.asarray(workload_hash)
    combined['schema_version'] = np.asarray(3)
    risks = validate_metadata(combined, rows, strict_families=strict_families)
    report = {'schema_version': 3, 'workload_sha256': workload_hash,
              'builder_sha256': collector.sha256(Path(__file__)),
              'metadata_validator_sha256': collector.sha256(Path(__file__).with_name('dataset_utils.py')),
              'complete': not missing,
              'missing_prompt_ids': missing, 'completed_requests': len(blocks),
              'aligned_passes': len(combined['X']), 'source_runs': source_runs,
              'split_passes': {s: int((combined['splits'] == s).sum()) for s in ['train', 'validation', 'test']},
              'split_requests': {s: len(set(combined['prompt_ids'][combined['splits'] == s]))
                                 for s in ['train', 'validation', 'test']},
              'requests': reports, 'leakage_warnings': risks,
              'alignment_policy': 'next target position and exact candidate tokens; original full 3-row labels',
              'gap_policy': 'pass_indices count all verification executions, including excluded partial passes'}
    combined['provenance_json'] = np.asarray(json.dumps(report, sort_keys=True))
    return combined, report


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run-dir', type=Path, help='Legacy single trace/attempt directory')
    mode.add_argument('--collection-dir', type=Path, nargs='+', help='Combine validated completed collection attempts')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--allow-partial', action='store_true')
    parser.add_argument('--strict-families', action='store_true')
    args = parser.parse_args()
    if args.collection_dir:
        output = args.output or Path('datasets/eagle3_expert_demand_v2.npz')
        arrays, report = combine_collections(args.collection_dir, allow_partial=args.allow_partial,
                                             strict_families=args.strict_families)
    else:
        directory = args.run_dir or Path('.')
        output = args.output or (directory / 'eagle3_expert_demand_v2.npz' if args.run_dir
                                 else Path('datasets/eagle3_expert_demand_v2.npz'))
        arrays, report = align_attempt(directory)
    save_npz(output, **arrays)
    print(json.dumps(report, indent=2))
    print('Saved:', output)


if __name__ == '__main__':
    main()
