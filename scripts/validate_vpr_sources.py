"""Audit source prompt reconstruction and complete raw-capture inventory coverage."""
import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'prompts')]
import pyarrow as pa
import collect_workload as collector
from collection_safety import validate_extension
from prompts.build_workload import SOURCES, format_prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'experiments/vpr_source_identity_validation_20261106_v1.json')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rows, freeze, _ = validate_extension(ROOT / 'prompts/workload_v4_overnight.jsonl',
                                         ROOT / 'prompts/workload_v4_overnight.provenance.json',
                                         collector.load_tokenizer(ROOT / 'models/qwen3-target/tokenizer.json'))
    tables, snapshots = {}, {}
    prefixes = {source: prefix for prefix, source, *_ in SOURCES}
    for row in rows:
        provenance = row['provenance']
        path = provenance['input_file']
        if path not in tables:
            snapshots[path] = collector.sha256(Path(path))
            if snapshots[path] != provenance['input_sha256']:
                raise ValueError('Source hash mismatch')
            tables[path] = pa.ipc.open_stream(pa.memory_map(path)).read_all()
        index = provenance['source_row']
        example = tables[path].slice(index, 1).to_pylist()[0]
        source_id = str(example.get('task_id', example.get('id', index)))
        if (source_id != row['source_id'] or format_prompt(prefixes[row['source']], example) != row['prompt']
                or provenance['input_record_id'] != row['id'] or provenance['source_split'] != 'train'):
            raise ValueError(f'Source reconstruction mismatch: {row["id"]}')
    completed = collector.read_sealed(ROOT / 'experiments/vpr_overnight_20261106/collection/checkpoint.json')['completed']
    coverage = []
    for directory in (ROOT / 'experiments/workload_v2_full_500',
                      ROOT / 'experiments/vpr_overnight_20261106/collection'):
        markers = list(directory.glob('attempts/*/*/complete.json'))
        sources = [directory / entry['source'] for marker in markers
                   for entry in collector.read_sealed(marker)['trace_inventory']]
        actual = {p for capture in directory.glob('sessions/*/capture') for p in collector.trace_paths(capture)}
        attempts = {p for p in directory.glob('attempts/*/*') if p.is_dir()}
        if (len(sources) != len(set(sources)) or set(sources) != actual
                or attempts != {m.parent for m in markers}):
            raise ValueError(f'Duplicate, orphaned, missing, or unassigned capture artifacts: {directory}')
        coverage.append({'collection': str(directory), 'requests': len(markers),
                         'unique_inventoried_capture_files': len(sources), 'unassigned_capture_files': 0,
                         'missing_capture_files': 0, 'orphan_attempt_directories': 0})
    report = {'validated_candidates': len(rows), 'validated_collected_requests': len(completed),
              'capture_inventory_coverage': coverage,
              'source_snapshots_sha256': snapshots, 'source_counts': dict(Counter(r['source'] for r in rows)),
              'policy': 'exact source ID, training source split, and format_prompt reconstruction from sealed local row',
              'mismatches': []}
    collector.write_json(args.output, report)
    print(f'Validated {len(rows)} source rows ({len(completed)} collected); report: {args.output}')


if __name__ == '__main__':
    main()
