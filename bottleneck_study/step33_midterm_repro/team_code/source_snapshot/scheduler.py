"""Deadline-first policy over uncalibrated per-layer ranking scores."""
from . import execution_trace as xt
import numpy as np
from functools import wraps
from time import perf_counter_ns


def measured_planning(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        start = perf_counter_ns()
        admissions = self.metrics['speculative_admission_ns']
        release = self.metrics['release_wait_ns']
        try:
            return method(self, *args, **kwargs)
        finally:
            elapsed = perf_counter_ns()-start
            self.metrics['planning_admission_ns'] += elapsed
            self.metrics['planning_release_wait_ns'] += self.metrics['release_wait_ns']-release
            self.metrics['planning_control_ns'] += max(0, elapsed
                - (self.metrics['speculative_admission_ns']-admissions)
                - (self.metrics['release_wait_ns']-release))
    return wrapped


def measured_component(name):
    def decorate(method):
        @wraps(method)
        def wrapped(self, *args, **kwargs):
            start = perf_counter_ns()
            try:
                return method(self, *args, **kwargs)
            finally:
                self.metrics[name] += perf_counter_ns()-start
        return wrapped
    return decorate


class ResidencyScheduler:
    def __init__(self, cache, *, layers=48, experts=128, lookahead=4, predicted_per_layer=8, eviction_policy='default'):
        if layers < 1 or experts < 1 or lookahead < 1 or not 0 <= predicted_per_layer <= experts:
            raise ValueError("Invalid scheduler dimensions/window")
        expected = {(l, e) for l in range(layers) for e in range(experts)}
        if set(cache.store.weights) != expected:
            raise ValueError("CPU store must contain every layer/expert")
        if eviction_policy not in ('default', 'belady'):
            raise ValueError('Unknown eviction policy')
        self.eviction_policy = eviction_policy
        self.cache = cache
        if xt._sink is not None:
            cache._trace_scheduler=self
            if cache.transfer_backend is not None: cache.transfer_backend.lifecycle._trace_cache=cache
        self.layers, self.experts = layers, experts
        self.lookahead, self.predicted_per_layer = lookahead, predicted_per_layer
        self.metrics = dict(predicted_experts_admitted=0, speculative_loads=0,
                            speculative_bytes=0, mandatory_loads=0, mandatory_bytes=0,
                            planning_admission_ns=0, planning_control_ns=0,
                            speculative_admission_ns=0, mandatory_admission_ns=0,
                            release_wait_ns=0, planning_release_wait_ns=0, demand_hits_on_speculative_load=0)
        self.active = False
        self.score_tie_rule = 'resident'
        self.belady_group_index = 0
        self.metrics.update(prediction_ranking_ns=0, protection_rebuild_ns=0,
                            candidate_sort_ns=0, victim_selection_ns=0,
                            victim_selection_calls=0, victim_candidates_examined=0,
                            advance_calls=0, candidates_examined=0,
                            skipped_resident=0, skipped_no_victim=0,
                            skipped_lower_value=0, demand_ready_wait_ns=0,
                            belady_lookup_ns=0, belady_lookup_calls=0,
                            belady_candidates_examined=0, belady_fallback_calls=0)
        self.protected = set()
        self.locked = set()
        self.used = set()

    @measured_planning
    def begin_pass(self, prediction_scores=None):
        if self.active:
            raise RuntimeError("End the current pass first")
        if prediction_scores is None:
            scores = None
        else:
            scores = np.asarray(prediction_scores, dtype=np.float64).copy()
            if scores.shape != (self.layers, self.experts) or not np.isfinite(scores).all():
                raise ValueError("Expected finite (layers, experts) scores")
        self.scores = scores
        self.selected = set()
        start = perf_counter_ns()
        if scores is not None:
            for layer in range(self.layers):
                # Legacy protocols favor residency; new trained heads specify
                # expert_id to reproduce the offline deterministic ranking.
                ranked = sorted(range(self.experts), key=lambda e: (
                    -scores[layer, e],
                    (layer, e) not in self.cache.resident if self.score_tie_rule == 'resident' else False, e))
                self.selected.update((layer, e) for e in ranked[:self.predicted_per_layer])
        self.metrics['prediction_ranking_ns'] += perf_counter_ns()-start
        if xt.active():
            xt.emit('scheduler.selection', __name__, payload={'selected':sorted(self.selected),
                'tie_break':'score,resident,expert_id', 'lookahead':self.lookahead})
        self.active, self.current = True, 0
        self.belady_group_index = 0
        self.cache.tracker.begin_pass()
        backend=self.cache.transfer_backend
        if backend is not None and backend.metrics is not None:
            backend.metrics.pass_boundary(self.cache.tracker.pass_id,'begin')
        self.prepared = False
        self._advance()

    def _check(self, layer):
        if not self.active or layer != self.current or layer >= self.layers:
            raise RuntimeError("Layers must execute once, in order, inside a pass")

    def _value(self, key):
        # Scores are uncalibrated: compare only within a layer. Earlier layer
        # deadlines outrank any later layer, regardless of score magnitude.
        if key not in self.selected or key[0] < self.current:
            return (0, 0, 0.)
        return (1, -key[0], float(self.scores[key]))

    @measured_component('victim_selection_ns')
    def _victim(self, *, mandatory):
        self.metrics['victim_selection_calls'] += 1
        candidates = set(self.cache.resident) - self.locked
        if not mandatory:
            candidates -= self.protected
        if not candidates:
            return None
        self.metrics['victim_candidates_examined'] += len(candidates)
        if self.eviction_policy == 'belady':
            trace = getattr(self, 'oracle_trace', None)
            if trace is not None and trace.mode == 'replay' and trace.active is not None:
                index = getattr(trace, 'future_index', None)
                if index is None:
                    raise RuntimeError('Belady requires a preloaded future-access index')
                start = perf_counter_ns()
                try:
                    self.metrics['belady_lookup_calls'] += 1
                    self.metrics['belady_candidates_examined'] += len(candidates)
                    epoch=(index.epoch_for(trace.cursor,self.current,self.belady_group_index)
                           if hasattr(index,'group_epochs') else trace.cursor*self.layers+self.current)
                    return index.victim(candidates, epoch,
                                        self.cache.recency)
                finally:
                    self.metrics['belady_lookup_ns'] += perf_counter_ns()-start
            self.metrics['belady_fallback_calls'] += 1
        return min(candidates, key=lambda k: (
            k in self.protected, self._value(k), self.cache.recency[k], k))

    def _admit(self, key, victim, kind):
        start = perf_counter_ns()
        if xt.active():
            rank = score = None
            if self.scores is not None:
                diagnostic_order = sorted(range(self.experts), key=lambda e: (
                    -self.scores[key[0], e], (key[0], e) not in self.cache.resident, e))
                rank = diagnostic_order.index(key[1])+1
                score = float(self.scores[key])
            xt.emit('admission.decision', __name__, layer_id=key[0], expert_id=key[1],
                    payload={'reason':kind, 'victim':victim, 'score':score, 'rank':rank})
        try:
            slot = self.cache.admit(key, victim, kind=kind)
            self.cache.load_origin[key] = kind
            return slot
        finally:
            self.metrics[kind+'_admission_ns'] += perf_counter_ns()-start

    def _advance(self):
        self.metrics['advance_calls'] += 1
        start = perf_counter_ns()
        previous_protected = self.protected if xt.active() else None
        self.protected = {k for k in self.selected
                          if self.current <= k[0] < self.current + self.lookahead}
        if xt.active() and previous_protected != self.protected:
            xt.cache_snapshot(self.cache, 'protection.change', locked=sorted(self.locked), protected=sorted(self.protected))
        self.metrics['protection_rebuild_ns'] += perf_counter_ns()-start
        start = perf_counter_ns()
        candidates = sorted(self.protected, key=lambda k: (
                k[0], -self.scores[k], k not in self.cache.resident, k[1]))
        self.metrics['candidate_sort_ns'] += perf_counter_ns()-start
        for key in candidates:
            self.metrics['candidates_examined'] += 1
            if xt.active():
                xt.emit('prefetch.candidate', __name__, layer_id=key[0], expert_id=key[1], payload={'score':float(self.scores[key])})
            if key in self.cache.resident:
                self.metrics['skipped_resident'] += 1
                if xt.active(): xt.emit('prefetch.skipped', __name__, layer_id=key[0], expert_id=key[1], payload={'reason':'resident_or_inflight'})
                continue
            victim = None
            if len(self.cache.resident) == self.cache.capacity:
                victim = self._victim(mandatory=False)
                if victim is None:
                    self.metrics['skipped_no_victim'] += 1
                    if xt.active(): xt.emit('prefetch.skipped', __name__, layer_id=key[0], expert_id=key[1], payload={'reason':'no_victim_or_predecessor_busy'})
                    continue
                if self._value(victim) >= self._value(key):
                    self.metrics['skipped_lower_value'] += 1
                    if xt.active(): xt.emit('prefetch.skipped', __name__, layer_id=key[0], expert_id=key[1], payload={'reason':'lower_value'})
                    continue
            from .transfer_lifecycle import WouldBlock
            try:
                self._admit(key, victim, 'speculative')
            except WouldBlock:
                self.metrics['skipped_no_victim'] += 1
                if xt.active(): xt.emit('prefetch.skipped', __name__, layer_id=key[0], expert_id=key[1], payload={'reason':'no_victim_or_predecessor_busy'})
                continue
            self.metrics['predicted_experts_admitted'] += 1
            self.metrics['speculative_loads'] += 1
            self.metrics['speculative_bytes'] += self.cache.store.slot_bytes

    @measured_planning
    def prepare_layer(self, layer_id):
        self._check(layer_id)
        self._advance()
        self.prepared = True

    def ensure_experts(self, layer_id, actual_expert_ids):
        self._check(layer_id)
        if not self.prepared:
            raise RuntimeError("prepare_layer must precede demand")
        ids = list(actual_expert_ids)
        if any(not isinstance(e, (int, np.integer)) or not 0 <= e < self.experts for e in ids):
            raise ValueError("Invalid expert ID")
        keys = {(layer_id, int(e)) for e in ids}
        # Atomic working-set contract: caller chunks tokens when a layer's
        # union exceeds capacity. Existing in-flight demand cannot be evicted.
        required = keys | self.locked
        if len(required) > self.cache.capacity:
            raise ValueError("Demand exceeds slots; execute/release smaller token groups")
        self.locked = required
        if xt.active(): xt.cache_snapshot(self.cache, 'group.lock', locked=sorted(self.locked), protected=sorted(self.protected))
        for key in sorted(keys):
            if xt.active():
                backend=self.cache.transfer_backend
                state=backend.lifecycle.state(backend.lifecycle.resident[key]).value if backend and key in self.cache.resident else ('READY' if key in self.cache.resident else 'ABSENT')
                xt.emit('cache.demand', __name__, layer_id=key[0], expert_id=key[1], cache_slot_id=self.cache.resident.get(key), payload={'hit':key in self.cache.resident, 'state':state})
            if key in self.cache.resident:
                self.cache.hits += 1
                if self.cache.load_origin.get(key) == 'speculative':
                    self.metrics['demand_hits_on_speculative_load'] += 1
            else:
                self.cache.misses += 1
                victim = None
                if len(self.cache.resident) == self.cache.capacity:
                    victim = self._victim(mandatory=True)
                    if victim is None:
                        raise RuntimeError("No evictable slot")
                self._admit(key, victim, 'mandatory')
                self.metrics['mandatory_loads'] += 1
                self.metrics['mandatory_bytes'] += self.cache.store.slot_bytes
            self.used.add(key)
            self.cache.tracker.demand(key)
        start = perf_counter_ns()
        with xt.scope('demand.acquire', __name__, gpu=True, layer_id=layer_id):
            self.cache.acquire_group(keys)
        self.metrics['demand_ready_wait_ns'] += perf_counter_ns()-start
        return {key[1]: self.cache.resident[key] for key in keys}

    def release_experts(self):
        """Call only after consuming a demand group, before reusing its slots."""
        start = perf_counter_ns()
        self.cache.release_group()
        if self.locked:
            self.belady_group_index += 1
        self.metrics['release_wait_ns'] += perf_counter_ns()-start
        for key in self.used:
            if key in self.cache.resident:
                self.cache.touch(key)
        self.used.clear()
        self.locked.clear()
        if xt.active(): xt.cache_snapshot(self.cache, 'group.unlock', locked=[], protected=sorted(self.protected))

    @measured_planning
    def finish_layer(self, layer_id):
        self._check(layer_id)
        if not self.prepared:
            raise RuntimeError("Layer was not prepared")
        self.release_experts()
        self.current += 1
        self.belady_group_index = 0
        self.prepared = False
        self._advance()

    def end_pass(self):
        if not self.active:
            raise RuntimeError("No active pass")
        if self.current != self.layers:
            raise RuntimeError("Incomplete pass; use abort_pass on failure")
        backend=self.cache.transfer_backend
        if backend is not None and backend.metrics is not None:
            backend.metrics.pass_boundary(self.cache.tracker.pass_id,'end')
        self.abort_pass(completed=True)

    def abort_pass(self, *, completed=False):
        self.release_experts()
        if not completed:
            self.cache.drain_transfers()
        self.cache.tracker.end_pass(aborted=not completed)
        self.active = False
        self.protected.clear()
        self.selected = set()
        self.scores = None
