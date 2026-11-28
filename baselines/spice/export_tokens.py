"""Export the exact token IDs behind every dataset pass from the raw collection traces.

CPU only, numpy only; run where the raw collections live (the collection instance):

  python -m baselines.spice.export_tokens \\
      --dataset experiments/vpr_merged_20261106_v1/eagle3_expert_demand_v3.npz \\
      --collections ~/cs2430-project/experiments/workload_v2_full_500 \\
                    ~/cs2430-project/experiments/vpr_overnight_20261106/collection \\
      --output experiments/spice_tokens_v1.npz

For each dataset row (a full verification pass keyed by attempt and target
position) it records the pass's 3 input tokens, including rejected draft
tokens, which never appear in the final output. For each request it records
the accepted token sequence (prompt + accepted outputs) rebuilt from the
routing traces themselves, which gives every pass's context.

Checks (any failure aborts unless noted):
- the raw routing at each pass position equals the dataset's `routing` row;
- the pass's first token equals the accepted token at that position;
- the rebuilt sequence is a prefix of result.json's prompt + output tokens.
Output is small (a few MB) and written atomically; an existing file is never overwritten.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(2 ** 20), b''):
            h.update(block)
    return h.hexdigest()


def load_routes(attempt_dir):
    """{position: (input_ids, routing)} from raw_routing/step_*.npz."""
    routes = {}
    for path in sorted((attempt_dir / 'raw_routing').glob('step_*.npz')):
        with np.load(path, allow_pickle=False) as trace:
            if trace['token_starts'].shape != (1,):
                raise ValueError(f'Batched trace not supported: {path}')
            position = int(trace['token_starts'][0])
            if position in routes:
                raise ValueError(f'Duplicate position {position}: {path}')
            routes[position] = (trace['input_ids'].astype(np.int64), trace['routing'])
    if 0 not in routes:
        raise ValueError(f'No prefill trace in {attempt_dir}')
    return routes


def accepted_sequence(routes):
    """Prompt + accepted tokens up to and including the last verification's first token."""
    positions = sorted(routes)
    sequence = list(routes[0][0])
    if len(positions) > 1 and positions[1] != len(sequence):
        raise ValueError('First verification does not follow the prefill')
    for previous, current in zip(positions[1:], positions[2:]):
        if len(sequence) != previous or not 1 <= current - previous <= len(routes[previous][0]):
            raise ValueError('Gap in the accepted sequence')
        sequence.extend(routes[previous][0][:current - previous])
    if len(positions) > 1:
        last = positions[-1]
        if len(sequence) != last:
            raise ValueError('Gap in the accepted sequence')
        sequence.append(int(routes[last][0][0]))
    return np.asarray(sequence, np.int64)


def find_attempt(collections, prompt_id, attempt_id):
    hits = [c / 'attempts' / prompt_id / attempt_id for c in collections
            if (c / 'attempts' / prompt_id / attempt_id).is_dir()]
    if len(hits) > 1:
        raise ValueError(f'Attempt {attempt_id} found in several collections: {hits}')
    return hits[0] if hits else None


def export(dataset_path, collections, *, allow_missing=False, limit_requests=0):
    collections = [Path(c).expanduser() for c in collections]
    with np.load(dataset_path, allow_pickle=False) as data:
        fields = {k: data[k] for k in ('attempt_ids', 'prompt_ids', 'target_positions', 'routing', 'splits')}
    attempts = list(dict.fromkeys(fields['attempt_ids'].tolist()))
    if limit_requests:
        attempts = attempts[:limit_requests]
    by_attempt = {}
    for row, attempt in enumerate(fields['attempt_ids'].tolist()):
        by_attempt.setdefault(attempt, []).append(row)
    rows, pass_tokens, request_index, sequences, kept, missing = [], [], [], [], [], []
    stats = dict(result_json_checked=0, result_json_absent=0)
    for attempt in attempts:
        prompt = str(fields['prompt_ids'][by_attempt[attempt][0]])
        directory = find_attempt(collections, prompt, attempt)
        if directory is None:
            missing.append(dict(prompt_id=prompt, attempt_id=attempt, rows=len(by_attempt[attempt])))
            continue
        routes = load_routes(directory)
        sequence = accepted_sequence(routes)
        result = directory / 'result.json'
        if result.exists():
            r = json.loads(result.read_text())
            full = np.asarray(list(r['prompt_token_ids']) + list(r['token_ids']), np.int64)
            if len(full) < len(sequence) or not np.array_equal(full[:len(sequence)], sequence):
                raise ValueError(f'Rebuilt sequence differs from result.json: {directory}')
            stats['result_json_checked'] += 1
        else:
            stats['result_json_absent'] += 1
        index = len(kept)
        for row in by_attempt[attempt]:
            position = int(fields['target_positions'][row])
            if position not in routes:
                raise ValueError(f'No raw trace at position {position}: {directory}')
            ids, routing = routes[position]
            if len(ids) != 3 or not np.array_equal(np.asarray(routing), fields['routing'][row]):
                raise ValueError(f'Raw routing differs from dataset row {row}: {directory}')
            if position >= len(sequence) or ids[0] != sequence[position]:
                raise ValueError(f'Pass token differs from accepted sequence at {position}: {directory}')
            rows.append(row)
            pass_tokens.append(ids)
            request_index.append(index)
        kept.append(attempt)
        sequences.append(sequence)
    if missing and not allow_missing:
        raise SystemExit(f'{len(missing)} requests not found in the collections, e.g. {missing[:3]}; '
                         'pass every collection directory or --allow-missing')
    offsets = np.concatenate([[0], np.cumsum([len(s) for s in sequences])]).astype(np.int64)
    arrays = dict(rows=np.asarray(rows, np.int64), pass_tokens=np.asarray(pass_tokens, np.int64).reshape(-1, 3),
                  pass_positions=fields['target_positions'][rows].astype(np.int64),
                  request_index=np.asarray(request_index, np.int64),
                  request_attempt_ids=np.asarray(kept), sequence_offsets=offsets,
                  sequence_tokens=np.concatenate(sequences) if sequences else np.zeros(0, np.int64))
    report = dict(dataset=str(dataset_path), dataset_sha256=sha256(dataset_path),
                  collections=[str(c) for c in collections], requests=len(kept), rows=len(rows),
                  dataset_rows=int(len(fields['attempt_ids'])), missing_requests=missing,
                  splits={s: int((fields['splits'][rows] == s).sum()) for s in ('train', 'validation', 'test')},
                  **stats)
    return arrays, report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--collections', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--allow-missing', action='store_true')
    p.add_argument('--limit-requests', type=int, default=0, help='Quick check on the first N requests')
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f'Refusing to overwrite {args.output}')
    arrays, report = export(args.dataset, args.collections, allow_missing=args.allow_missing,
                            limit_requests=args.limit_requests)
    arrays['report_json'] = np.asarray(json.dumps(report, sort_keys=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + '.tmp.npz')
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, args.output)
    print(json.dumps({k: v for k, v in report.items() if k != 'missing_requests'}, indent=2))
    print(f'Missing requests: {len(report["missing_requests"])}. Wrote {args.output} '
          f'(sha256 {sha256(args.output)})')


if __name__ == '__main__':
    main()
