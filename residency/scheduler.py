"""Deadline-first policy over uncalibrated per-layer ranking scores."""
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


class ResidencyScheduler:
    def __init__(self, cache, *, layers=48, experts=128, lookahead=4, predicted_per_layer=8):
        if layers < 1 or experts < 1 or lookahead < 1 or not 0 <= predicted_per_layer <= experts:
            raise ValueError("Invalid scheduler dimensions/window")
        expected = {(l, e) for l in range(layers) for e in range(experts)}
        if set(cache.store.weights) != expected:
            raise ValueError("CPU store must contain every layer/expert")
        self.cache = cache
        self.layers, self.experts = layers, experts
        self.lookahead, self.predicted_per_layer = lookahead, predicted_per_layer
        self.metrics = dict(predicted_experts_admitted=0, speculative_loads=0,
                            speculative_bytes=0, mandatory_loads=0, mandatory_bytes=0,
                            planning_admission_ns=0, planning_control_ns=0,
                            speculative_admission_ns=0, mandatory_admission_ns=0,
                            release_wait_ns=0, planning_release_wait_ns=0, demand_hits_on_speculative_load=0)
        self.active = False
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
        if scores is not None:
            for layer in range(self.layers):
                # Equal scores favor existing residency, then stable expert ID.
                ranked = sorted(range(self.experts), key=lambda e: (
                    -scores[layer, e], (layer, e) not in self.cache.resident, e))
                self.selected.update((layer, e) for e in ranked[:self.predicted_per_layer])
        self.active, self.current = True, 0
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

    def _victim(self, *, mandatory):
        candidates = set(self.cache.resident) - self.locked
        if not mandatory:
            candidates -= self.protected
        if not candidates:
            return None
        return min(candidates, key=lambda k: (
            k in self.protected, self._value(k), self.cache.recency[k], k))

    def _admit(self, key, victim, kind):
        start = perf_counter_ns()
        try:
            slot = self.cache.admit(key, victim)
            self.cache.load_origin[key] = kind
            return slot
        finally:
            self.metrics[kind+'_admission_ns'] += perf_counter_ns()-start

    def _advance(self):
        self.protected = {k for k in self.selected
                          if self.current <= k[0] < self.current + self.lookahead}
        for key in sorted(self.protected, key=lambda k: (
                k[0], -self.scores[k], k not in self.cache.resident, k[1])):
            if key in self.cache.resident:
                continue
            victim = None
            if len(self.cache.resident) == self.cache.capacity:
                victim = self._victim(mandatory=False)
                if victim is None or self._value(victim) >= self._value(key):
                    continue
            self._admit(key, victim, 'speculative')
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
        for key in sorted(keys):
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
        self.cache.store.synchronize()
        return {key[1]: self.cache.resident[key] for key in keys}

    def release_experts(self):
        """Call only after consuming a demand group, before reusing its slots."""
        start = perf_counter_ns()
        self.cache.store.synchronize()
        self.metrics['release_wait_ns'] += perf_counter_ns()-start
        for key in self.used:
            if key in self.cache.resident:
                self.cache.touch(key)
        self.used.clear()
        self.locked.clear()

    @measured_planning
    def finish_layer(self, layer_id):
        self._check(layer_id)
        if not self.prepared:
            raise RuntimeError("Layer was not prepared")
        self.release_experts()
        self.current += 1
        self.prepared = False
        self._advance()

    def end_pass(self):
        if not self.active:
            raise RuntimeError("No active pass")
        if self.current != self.layers:
            raise RuntimeError("Incomplete pass; use abort_pass on failure")
        self.abort_pass()

    def abort_pass(self):
        self.release_experts()
        self.active = False
        self.protected.clear()
        self.selected = set()
        self.scores = None
