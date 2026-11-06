"""Bounded opt-in observations. Never polls cache state or imports CUDA when off."""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import contextvars
import functools
import json
import os
import threading
import time
import uuid

_sink = None
_context = contextvars.ContextVar('vpr_trace_context', default={})


def clock_domain():
    try:
        boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        namespace = os.readlink('/proc/self/ns/time')
        return f'CLOCK_MONOTONIC:{boot}:{namespace}'
    except OSError:
        return f'unaligned:{os.getpid()}'


class Collector:
    def __init__(self, directory, request_id, *, max_events=100000, max_bytes=256*1024**2,
                 record_text=False, deep=False):
        if max_events < 2 or max_bytes < 4096:
            raise ValueError('Trace bounds too small')
        self.directory = Path(directory)
        self.request_id = request_id
        self.producer = f'{os.getpid()}-{uuid.uuid4().hex}'
        self.domain = clock_domain()
        self.max_events, self.max_bytes = max_events, max_bytes
        self.record_text, self.deep = record_text, deep
        self.lock = threading.RLock()
        self.records, self.size, self.sequence = [], 0, 0
        self.capped = False
        self.gpu = []
        self.overhead_ns = 0
        self.context = {}
        self.pass_count = 0
        self.max_passes = int(os.getenv('VPR_TRACE_MAX_PASSES', '16'))
        self.max_gpu = 20000
        self.flushed_path = None
        self.finalizing = False
        self.partial_path = None
        self.last_draft_operation = None
        self.load_contexts = {}
        self.proposal_origins = {}

    def emit(self, event_type, *, source, **fields):
        start = time.monotonic_ns()
        with self.lock:
            if self.capped or self.finalizing:
                return None
            self.sequence += 1
            values = {**self.context, **_context.get(), **fields}
            payload = values.pop('payload', {})
            for private in ('selected', 'token_rows', 'phase'):
                values.pop(private, None)
            event = dict(schema_version=1, event_id=f'{self.producer}:{self.sequence}',
                producer_id=self.producer, producer_sequence=self.sequence,
                event_type=event_type, host_monotonic_ns=time.monotonic_ns(),
                wall_time_utc=datetime.now(timezone.utc).isoformat(), time_domain=self.domain,
                pid=os.getpid(), thread_id=threading.get_ident(), source=source,
                request_id=self.request_id, verification_pass_id=None, proposal_id=None,
                origin_pass_id=None, consumer_pass_id=None,
                layer_id=None, verification_position=None, token_id=None, expert_id=None,
                cache_slot_id=None, slot_generation=None, transfer_id=None, operation_id=None,
                parent_operation_id=None, dependencies=[], device=None, cuda_stream=None,
                measurement_kind='host_observation', payload=payload)
            event.update(values)
            proposal = event.get('proposal_id')
            current_pass = event.get('verification_pass_id')
            if event_type == 'proposal.publish':
                self.proposal_origins[proposal] = current_pass
            if event_type.startswith(('draft.', 'ridge.', 'prediction.', 'proposal.')):
                event['origin_pass_id'] = self.proposal_origins.get(proposal)
                if event_type.startswith('draft.') or event_type == 'proposal.publish':
                    event['origin_pass_id'] = current_pass
                event['consumer_pass_id'] = current_pass if event_type == 'prediction.consume' else None
                # Generation happens during an origin forward; it is not verification.
                if event_type not in ('prediction.consume', 'prediction.missing', 'proposal.matched'):
                    event['verification_pass_id'] = None
                if event_type == 'ridge.feature.enqueued':
                    event['origin_pass_id'] = current_pass
                    event['proposal_id'] = None
                if event_type.startswith('draft.') and 'proposal_id' not in fields:
                    event['proposal_id'] = None
            # A detached serialization is also the bounded immutable snapshot boundary.
            encoded = json.dumps(event, allow_nan=False, separators=(',', ':'))
            if len(self.records) >= self.max_events-1 or self.size+len(encoded.encode()) > self.max_bytes-2048:
                self.capped = True
                event.update(event_type='trace.limit', payload={'reason':'event_or_byte_cap',
                    'incomplete':True}, operation_id=None)
                encoded = json.dumps(event, separators=(',', ':'))
            self.records.append(encoded)
            self.size += len(encoded.encode())+1
            self.overhead_ns += time.monotonic_ns()-start
            return event['event_id']

    def flush(self):
        with self.lock:
            if self.flushed_path is not None:
                return self.flushed_path
            self.finalizing = True
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / f'producer-{self.producer}.jsonl'
            # Failed staging files remain available for diagnosis. Each retry gets
            # a fresh staging path; only a fully synced file can become canonical.
            if path.exists():
                raise FileExistsError(f'Trace producer collision: {path}')
            partial = self.directory / f'producer-{self.producer}.{uuid.uuid4().hex}.partial'
            self.partial_path = str(partial)
            with partial.open('x') as stream:
                for record in self.records:
                    stream.write(record+'\n')
                stream.flush()
                os.fsync(stream.fileno())
            os.link(partial, path)  # atomic publication, never replaces an owner
            self.flushed_path = str(path)
            partial.unlink()
            return str(path)


def configure(directory, request_id, **kwargs):
    global _sink
    _sink = Collector(directory, request_id, **kwargs)
    return _sink


def initialize():
    """Called once at module import in each process; no file writes when disabled."""
    if os.getenv('VPR_TRACE_EXECUTION', '0') == '1':
        configure(os.environ['VPR_TRACE_DIRECTORY'], os.environ['VPR_TRACE_REQUEST_ID'],
            max_events=int(os.getenv('VPR_TRACE_MAX_EVENTS', '100000')),
            max_bytes=int(os.getenv('VPR_TRACE_MAX_BYTES', str(256*1024**2))),
            record_text=os.getenv('VPR_TRACE_RECORD_TEXT', '0') == '1',
            deep=os.getenv('VPR_TRACE_DEEP', '0') == '1')


def active():
    return _sink is not None and not _sink.capped and bool(_sink.context.get('selected'))


def emit(event_type, source, **fields):
    if active():
        return _sink.emit(event_type, source=source, **fields)


def select(request_id, *, external_id=None):
    if _sink is None:
        return False
    selected = request_id == _sink.request_id or external_id == _sink.request_id
    _sink.context['selected'] = selected
    if selected:
        _sink.context['request_id'] = request_id
    return selected


def begin_pass(request_id, tokens, positions, *, prefill=False, proposal=None):
    if not active():
        return
    _sink.pass_count += 1
    if _sink.pass_count > _sink.max_passes:
        emit('trace.limit', __name__, payload={'reason':'pass_cap', 'incomplete':True})
        _sink.capped = True
        return
    _sink.context.update(verification_pass_id=f'{request_id}/pass{_sink.pass_count}',
        proposal_id=proposal_key(proposal), layer_id=None)
    _sink.context['token_rows'] = list(zip(tokens, positions))
    _sink.context['phase'] = 'prefill' if prefill else 'decode'
    emit('target.inputs', __name__, payload={'tokens':tokens if not prefill or _sink.record_text else None, 'positions':positions,
        'phase':'prefill' if prefill else ('verification' if len(tokens)>1 else 'decode'),
        'proposal':proposal, 'gamma':2})


def proposal_key(identity):
    if identity is None:
        return None
    return f"{identity['worker']}:{identity['generation']}:{identity['sequence']}"


@contextmanager
def scope(event_type, source, *, gpu=False, **fields):
    if not active():
        yield
        return
    op = f'{_sink.producer}/op{uuid.uuid4().hex}'
    parent = _context.get().get('operation_id')
    token = _context.set({**_context.get(), **fields, 'operation_id':op,
                          'parent_operation_id':parent})
    begin = time.monotonic_ns()
    emit(event_type+'.start', source)
    pair = gpu_start(op, event_type) if gpu else None
    try:
        yield
    except BaseException as error:
        emit(event_type+'.error', source, payload={'error_type':type(error).__name__})
        raise
    finally:
        gpu_end(pair)
        if event_type=='draft.invocation':
            _sink.last_draft_operation=op
        emit(event_type+'.end', source, payload={'host_duration_ns':time.monotonic_ns()-begin})
        _context.reset(token)


def observed(event_type, *, gpu=False):
    """Disabled wrapper does not construct event payloads."""
    def decorate(function):
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            if not active():
                return function(*args, **kwargs)
            fields = {'layer_id':args[0].experts.layer_id} if event_type=='moe.layer' else {}
            with scope(event_type, function.__module__+'.'+function.__qualname__, gpu=gpu, **fields):
                return function(*args, **kwargs)
        return wrapped
    return decorate


def gpu_start(operation_id, label, stream=None):
    if not active():
        return None
    if len(_sink.gpu) >= _sink.max_gpu:
        emit('trace.gpu_limit', __name__, payload={'reason':'CUDA bracket cap; further durations unavailable'})
        return None
    import torch
    if not torch.cuda.is_initialized():
        return None
    stream = stream or torch.cuda.current_stream()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record(stream)
    record = dict(start=start, end=end, stream=stream, operation_id=operation_id, label=label,
                  context=dict(_sink.context), ended=False)
    _sink.gpu.append(record)
    emit('cuda.bracket.enqueue', __name__, operation_id=operation_id,
         device=str(stream.device), cuda_stream=str(stream.cuda_stream),
         measurement_kind='host_enqueue', payload={'label':label})
    return record


def gpu_end(record):
    if record is not None:
        record['end'].record(record['stream'])
        record['ended'] = True


def resolve_gpu():
    """Explicit post-response boundary. Event-specific synchronization, no global fence."""
    if _sink is None:
        return
    for record in _sink.gpu:
        if record['ended']:
            record['end'].synchronize()
            old = _sink.context
            _sink.context = record['context']
            emit('cuda.duration', __name__, operation_id=record['operation_id'],
                device=str(record['stream'].device), cuda_stream=str(record['stream'].cuda_stream),
                transfer_id=record['operation_id'] if record['label']=='transfer.copy' else None,
                measurement_kind='cuda_elapsed', payload={'label':record['label'],
                    'duration_ms':record['start'].elapsed_time(record['end']),
                    'limitation':'stream bracket; not exact kernel start/end or host-aligned GPU time'})
            _sink.context = old
    _sink.gpu.clear()


def cache_snapshot(cache, transition, **fields):
    if not active():
        return
    if cache.transfer_backend is not None:
        slots = lifecycle_slots(cache.transfer_backend.lifecycle)
    else:
        owners = {slot:key for key,slot in cache.resident.items()}
        slots = [dict(slot_id=i, layer_id=owners[i][0] if i in owners else None,
                      expert_id=owners[i][1] if i in owners else None,
                      state='READY' if i in owners else 'EMPTY', generation=None)
                 for i in range(cache.capacity)]
    scheduler=getattr(cache,'_trace_scheduler',None)
    protection={'locked':sorted(scheduler.locked), 'protected':sorted(scheduler.protected),
                'recency':[[*k,v] for k,v in cache.recency.items()]} if scheduler else {}
    emit('cache.snapshot', __name__, payload={'transition':transition, 'slots':slots, **protection,
         'logical_resident':[list(k) for k in cache.resident],
         'static_routed_experts':[], **fields})


def lifecycle_slots(lifecycle):
    def row(slot, index):
        h = slot.handle
        return dict(slot_id=index, state=slot.state.value, generation=slot.generation,
            layer_id=h.key[0] if h else None, expert_id=h.key[1] if h else None,
            transfer_id=f'load{h.load_id}' if h else None, origin=h.origin if h else None,
            submitted=slot.submitted, settled=slot.settled,
            write_dependency=f'load{h.load_id}/ready' if h and slot.event else None,
            readers=[dict(reader_id=r, completion_recorded=e is not None)
                     for r,e in slot.readers.items()],
            predecessor=row(slot.predecessor,index) if slot.predecessor else None)
    return [row(slot,i) for i,slot in enumerate(lifecycle._slots)]


def transition(lifecycle, name, handle=None, **details):
    if not active():
        return
    fields = {} if handle is None else dict(layer_id=handle.key[0], expert_id=handle.key[1],
        cache_slot_id=handle.slot, slot_generation=handle.generation, transfer_id=f'load{handle.load_id}')
    if handle is not None:
        if name in ('reserve','reserve_ordered'):
            _sink.load_contexts[handle.load_id]={key:_sink.context.get(key) for key in ('request_id','verification_pass_id','proposal_id')}
        details['origin_context']=_sink.load_contexts.get(handle.load_id, {'unknown':'load predates capture'})
    cache=getattr(lifecycle,'_trace_cache',None)
    scheduler=getattr(cache,'_trace_scheduler',None)
    protection={'locked':sorted(scheduler.locked), 'protected':sorted(scheduler.protected)} if scheduler else {}
    emit('cache.transition', __name__, **fields,
         payload={'transition':name, 'slots':lifecycle_slots(lifecycle), **protection, **details})


def rankings(scores):
    return [[{'expert_id':e, 'score':float(row[e])} for e in
             sorted(range(len(row)), key=lambda e:(-float(row[e]),e))[:8]] for row in scores]


def routing(layer, rows, weights=None):
    if not active():
        return
    from collections import Counter
    tokens = _sink.context.get('token_rows', [])
    payload = {'rows':[dict(row=i, token_id=tokens[i][0] if i<len(tokens) and (_sink.context.get('phase')!='prefill' or _sink.record_text) else None,
        position=tokens[i][1] if i<len(tokens) else None, experts=list(row))
        for i,row in enumerate(rows)], 'occurrences':dict(Counter(e for row in rows for e in row))}
    emit('router.rows', __name__, layer_id=layer, payload=payload)
    if _sink.deep and weights is not None:
        # Diagnostic-only clone; defer D2H until the request has finished.
        _deep_weights.append((dict(_sink.context), layer, weights.detach().clone()))


_deep_weights = []

def resolve_deep():
    for context, layer, weights in _deep_weights:
        old = _sink.context
        _sink.context = context
        emit('router.weights', __name__, layer_id=layer,
             payload={'weights':weights.cpu().tolist(), 'post_request_readback':True})
        _sink.context = old
    _deep_weights.clear()


def _after_fork():
    global _sink, _context, _deep_weights
    previous = _sink
    _context = contextvars.ContextVar('vpr_trace_context', default={})
    _deep_weights = []
    _sink = None
    if previous is not None:
        configure(previous.directory, previous.request_id,
                  max_events=previous.max_events, max_bytes=previous.max_bytes,
                  record_text=previous.record_text, deep=previous.deep)


os.register_at_fork(after_in_child=_after_fork)
initialize()


def select_internal(request_id):
    if _sink is None:
        return False
    import re
    external = _sink.request_id
    if request_id == external or re.fullmatch(re.escape(external)+r'-[0-9a-fA-F]{8}', request_id):
        return select(request_id, external_id=external)
    _sink.context['selected'] = False
    return False


def layer_entry(experts):
    if active():
        cache = experts.routed_experts.quant_method.cached_execution.cache
        cache_snapshot(cache, 'moe.entry')


def flush():
    if _sink is not None:
        if _sink.finalizing:
            return _sink.flush()
        emit('trace.overhead', __name__, payload={'collector_host_ns':_sink.overhead_ns,
             'events':len(_sink.records), 'serialized_bytes':_sink.size,
             'excludes':'payload construction, CUDA event overhead, diagnostic copies, finalization'})
        return _sink.flush()
