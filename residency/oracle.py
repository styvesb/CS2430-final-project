"""Opt-in, fail-closed ground-truth recording and preloaded Oracle-K8 replay."""
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter_ns
import numpy as np

SCHEMA = 'oracle-k8-v1'
MAX_PASSES = 4096
MAX_BYTES = 64 * 1024 * 1024


def semantic(identity, tokens, positions):
    if (identity is None or len(identity['tokens']) != 2
            or list(tokens)[1:] != identity['tokens']
            or list(positions) != [identity['target_start'], *identity['positions']]
            or len(tokens) != 3):
        raise ValueError('Unsupported or mismatched oracle verification')
    return dict(target_start=identity['target_start'], proposal_tokens=list(identity['tokens']),
                input_tokens=list(tokens), positions=list(positions))


def ranked_scores(routing):
    routes = np.asarray(routing)
    if (routes.shape != (48, 3, 8) or routes.dtype.kind not in 'iu'
            or np.any(routes < 0) or np.any(routes >= 128)
            or any(len(set(row)) != 8 for layer in routes for row in layer)):
        raise ValueError('Expected original expert IDs (48,3,8)')
    scores = np.empty((48, 128), dtype=np.float32)
    for layer, rows in enumerate(routes):
        counts = np.bincount(rows.reshape(-1), minlength=128)
        first = {int(e): p for p in range(2, -1, -1) for e in rows[p]}
        order = sorted(range(128), key=lambda e: (-int(counts[e]), first.get(e, 3), e))
        scores[layer, order] = np.arange(128, 0, -1, dtype=np.float32)
    return scores


class OracleTrace:
    """One active pass; replay file loaded once, no replay file I/O thereafter.

    Request ordinals bind to full live identities, never batch rows. Explicit
    reset rewinds only at a drained request boundary supplied by the caller.
    """
    def __init__(self, path, mode):
        if mode not in ('record', 'replay'):
            raise ValueError('Oracle mode must be record or replay')
        self.path, self.mode = Path(path), mode
        self.active = None
        self.cursor = 0
        self.bindings = {}
        self.sequences = {}
        self.starts = {}
        self.lookup_ns = self.matches = self.rejections = 0
        if mode == 'record':
            with self.path.open('x') as f:
                f.write(json.dumps(dict(schema=SCHEMA, layers=48, positions=3, topk=8))+'\n')
            self.records = None
        else:
            if self.path.stat().st_size > MAX_BYTES:
                raise ValueError('Oracle trace exceeds preload bound')
            with self.path.open() as f:
                header = json.loads(next(f))
                if header != dict(schema=SCHEMA, layers=48, positions=3, topk=8):
                    raise ValueError('Invalid oracle trace schema')
                self.records = [json.loads(line) for line in f]
            if len(self.records) > MAX_PASSES:
                raise ValueError('Oracle trace exceeds pass bound')
            source_sequences = {}
            source_starts = {}
            for row in self.records:
                if set(row) != {'request', 'semantic', 'routing', 'source_identity'}:
                    raise ValueError('Invalid oracle record')
                ranked_scores(row['routing'])
                info = row['semantic']
                if (type(row['request']) is not int or row['request'] < 0
                        or semantic(row['source_identity'], info['input_tokens'], info['positions']) != info):
                    raise ValueError('Invalid oracle semantic metadata')
                source = row['source_identity']
                key = (source['worker'], source['generation'], source['request_id'])
                if (source['sequence'] <= source_sequences.get(key, -1)
                        or info['target_start'] <= source_starts.get(key, -1)):
                    raise ValueError('Reused or stale source trace')
                source_sequences[key] = source['sequence']
                source_starts[key] = info['target_start']
        self.future_index = None
        if mode == 'replay':
            from .belady import eviction_policy, FutureAccessIndex
            if eviction_policy() == 'belady':
                import os
                self.future_index = FutureAccessIndex.from_records(self.records,
                    capacity=int(os.getenv('VLLM_CPU_EXPERT_CACHE_SLOTS','64')))

    def begin(self, identity, tokens, positions):
        start = perf_counter_ns()
        try:
            if self.active is not None:
                raise ValueError('Unfinished oracle pass')
            if self.cursor >= MAX_PASSES or len(self.bindings) >= MAX_PASSES:
                raise ValueError('Oracle trace capacity exhausted')
            key = (identity['worker'], identity['generation'], identity['request_id'])
            if identity['sequence'] <= self.sequences.get(key, -1):
                raise ValueError('Reused or stale oracle proposal')
            info = semantic(identity, tokens, positions)
            if info['target_start'] <= self.starts.get(key, -1):
                raise ValueError('Reused or stale oracle target position')
            ordinal = self.bindings.get(key, len(self.bindings))
            if self.mode == 'replay':
                if self.cursor >= len(self.records):
                    raise ValueError('Missing oracle record')
                row = self.records[self.cursor]
                if row['request'] != ordinal or row['semantic'] != info:
                    raise ValueError('Oracle semantic alignment mismatch')
                scores = ranked_scores(row['routing'])
            else:
                row = dict(request=ordinal, semantic=info, routing=[], source_identity=deepcopy(identity))
                scores = None
            self.bindings[key] = ordinal
            self.sequences[key] = identity['sequence']
            self.starts[key] = info['target_start']
            self.active = dict(record=deepcopy(row), next_layer=0)
            return scores
        except (ValueError, KeyError):
            self.rejections += 1
            raise
        finally:
            self.lookup_ns += perf_counter_ns()-start

    def layer(self, layer, rows):
        if self.active is None:
            return
        state = self.active
        if layer != state['next_layer']:
            raise ValueError('Oracle layer order mismatch')
        values = np.asarray(rows)
        if values.shape != (3, 8):
            raise ValueError('Truncated oracle routing')
        if self.mode == 'record':
            state['record']['routing'].append(deepcopy(rows))
        elif rows != state['record']['routing'][layer]:
            self.rejections += 1
            raise ValueError('Oracle target routing diverged')
        state['next_layer'] += 1

    def finish(self):
        if self.active is None:
            return
        if self.active['next_layer'] != 48:
            raise ValueError('Incomplete oracle pass')
        row = self.active['record']
        if self.mode == 'record':
            ranked_scores(row['routing'])
            with self.path.open('a') as f:
                f.write(json.dumps(row)+'\n')
        self.cursor += 1
        self.matches += 1
        self.active = None

    def abort(self):
        # Never publish a partial recording; replay is invalid after an abort.
        was_active = self.active is not None
        self.active = None
        if self.mode == 'replay' and was_active:
            self.cursor = len(self.records)

    def reset(self):
        if self.active is not None:
            raise ValueError('Cannot reset an active oracle pass')
        if self.mode != 'replay':
            raise ValueError('Recording cannot be rewound')
        self.cursor = 0
        self.bindings.clear()
        self.sequences.clear()
        self.starts.clear()

    def diagnostics(self):
        return dict(mode=self.mode, passes=self.matches, rejected=self.rejections,
                    lookup_ns=self.lookup_ns, cursor=self.cursor, active=self.active is not None,
                    remaining_records=len(self.records)-self.cursor if self.records is not None else None)


def configured_trace():
    import os
    record, replay = os.getenv('VLLM_RESIDENCY_ORACLE_RECORD'), os.getenv('VLLM_RESIDENCY_ORACLE_REPLAY')
    if record and replay:
        raise ValueError('Oracle recording and replay are mutually exclusive')
    if not (record or replay):
        return None
    if os.getenv('VLLM_RESIDENCY_PROPOSAL_IDENTITY') != '1':
        raise ValueError('Oracle requires proposal identity validation')
    if replay and (os.getenv('VLLM_RESIDENCY_GUIDED') != '1'
                   or os.getenv('VLLM_RESIDENCY_PREFETCH_BUDGET', '8') != '8'):
        raise ValueError('Oracle replay requires guided K=8')
    return OracleTrace(record or replay, 'record' if record else 'replay')


def begin_verified(trace, matched, req_ids, tokens, positions, bounds, *, unsupported=False):
    """No stream operations or pass initialization; unsupported steps stay demand-only."""
    if trace is None:
        return None
    if unsupported or len(req_ids) != 1 or len(matched) != 1:
        trace.rejections += 1
        return None
    identity = next(iter(matched.values()))
    if req_ids[0] != identity['request_id']:
        raise ValueError('Oracle batch/request mismatch')
    start, end = bounds[:2]
    return trace.begin(identity, tokens[start:end], positions[start:end])
