"""Deadline-first policy over uncalibrated per-layer ranking scores."""
from . import execution_trace as xt
from .future_belady import NO_CANDIDATE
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


# Expected-next-use eviction (opt-in, VPR_EVICTION_RULE=enu): prior use rate of an
# unseen expert (mean experts used per layer per pass / experts) and its weight in passes.
USE_RATE_PRIOR = 16.3 / 128
USE_RATE_PRIOR_WEIGHT = 2.0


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
        self._victim_for = None  # key being admitted; selects the page in a paged pool
        import os
        self.eviction_rule = os.getenv('VPR_EVICTION_RULE', 'lru')
        if self.eviction_rule not in ('lru', 'enu', 'enu_next'):
            raise ValueError('VPR_EVICTION_RULE must be lru, enu or enu_next')
        # enu_next: enu, plus a learned estimate of use in the *next* pass. The pass scores given
        # to begin_pass are then next-pass draft scores (prefetch budget must be 0) and
        # next_combiner holds logistic weights [bias, draft score, used this pass, use rate
        # before this pass, used previous pass]. Without scores a pass falls back to enu.
        self.next_rule = self.eviction_rule == 'enu_next'
        # Prefetch planning prototypes (opt-in, off by default):
        #   VPR_PLAN_FAST=1          same selection and the same prefetch decisions with far less host work per pass
        #   prefetch_min_score       (VPR_PREFETCH_MIN_SCORE, or set by the runner) of the top-budget experts per layer,
        #                            keep only those scoring at least this; None keeps the fixed budget
        #   VPR_PREFETCH_LOOKAHEAD   layers ahead of the running layer that prefetch covers (default: constructor value)
        self.plan_fast = os.getenv('VPR_PLAN_FAST', '0') == '1'
        self.prefetch_min_score = float(os.environ['VPR_PREFETCH_MIN_SCORE']) if os.getenv('VPR_PREFETCH_MIN_SCORE') else None
        self.lookahead = int(os.getenv('VPR_PREFETCH_LOOKAHEAD', self.lookahead))
        if self.lookahead < 1:
            raise ValueError('VPR_PREFETCH_LOOKAHEAD must be at least 1')
        self._selected_layers = self._selected_ties = None
        self.next_combiner = None
        # dual_next_scores (set by the runner before a pass, consumed by begin_pass): next-pass scores for eviction when
        # the pass scores given to begin_pass are current-pass scores that drive prefetch. Both heads then work together.
        self.dual_next_scores = None
        # prefetch_rate (set by the runner, needs VPR_PLAN_FAST): at most this many prefetch loads per layer step, issued
        # only after the running layer's own loads (and at the start of a pass), most probable candidate first. The
        # link is idle for about one copy between two layers, so a small rate fills that gap without queueing
        # prefetches ahead of loads the running layer is waiting for. None keeps the original behaviour.
        # prefetch_burst: the limit for the planning call at the start of a pass (the link is idle for several copies
        # there); None uses prefetch_rate. With a rate limit, a prefetch also never takes the slot of an expert the layer
        # that just ran has used: its kernel may still be queued, and the copy would have to wait for it.
        # prefetch_min_pass_loads (set by the runner): prefetch only in a pass that follows a pass with at least this many
        # expert loads. Prefetch pays when the link is saturated; with few loads per pass the pass is host-bound and a
        # wrong prefetch is pure cost, so nothing is selected in such a pass
        # and it runs like demand mode.
        self.prefetch_rate = None
        self.prefetch_burst = None
        self.prefetch_min_pass_loads = None
        self._pass_start_loads = self._previous_pass_loads = None
        self._advance_after_demand = True
        self._advance_at_begin = False
        # prefetch_combiner (set by the runner, needs the enu rule): logistic weights [bias, head score, use rate].
        # For experts not used in the previous pass the head's score is replaced by this combination, so that the
        # score threshold acts on a probability that also knows how often the expert has been used in this request.
        self.prefetch_combiner = None
        # evict_pass_scores (set by the runner; needs enu_next with next-pass scores given beside the pass scores): how the
        # eviction estimate reads the CURRENT-pass scores for layers that have not run yet in this pass. None keeps the
        # use rate as the chance that an expert is used in this pass (worktree 6 behaviour); 'sigmoid' reads the pass
        # scores as logits; 'positive' reads them as an exact oracle (score > 0 = used in this pass).
        self.evict_pass_scores = None
        if self.next_rule:
            self.eviction_rule = 'enu'
        if self.eviction_rule == 'enu':
            # Default victim = resident with the largest expected time to next use:
            # layers until its layer runs again, plus one pass (all layers) for every
            # further pass it is expected to stay unused, from its decayed use rate.
            if eviction_policy != 'default':
                raise ValueError('Expected-next-use eviction requires the default policy')
            self.use_decay = float(os.getenv('VPR_EVICTION_DECAY', '0.9'))
            if not 0 < self.use_decay <= 1:
                raise ValueError('VPR_EVICTION_DECAY must be in (0, 1]')
            index = np.arange(layers)
            self._layer_of = np.repeat(index, experts)
            distance = np.where(index[None, :] > index[:, None], index[None, :] - index[:, None],
                                layers - (index[:, None] - index[None, :]))
            self._distance = distance[:, self._layer_of].astype(np.float64)  # [running layer, key]
            self._selected_mask = None
            self._layer_used = set()
            pages = getattr(cache, 'pages', 1)
            self._page_masks = ([(self._layer_of * pages // layers) == page for page in range(pages)]
                                if pages > 1 else None)
            cache.enable_mask(layers, experts)
            self._reset_use_rates()

    def _reset_use_rates(self):
        self._use_count = np.zeros(self.layers * self.experts)
        self._layer_runs = np.zeros(self.layers)
        self._rate_term = np.full(self.layers * self.experts, self.layers * (1.0 / USE_RATE_PRIOR - 1.0))
        self._prev_used = np.zeros(self.layers * self.experts, dtype=bool)   # used in the layer's latest run (prefetch combiner only)
        if self.next_rule:
            keys = self.layers * self.experts
            self._rate = np.full(keys, USE_RATE_PRIOR)       # use rate after each layer's latest run
            self._used_last = np.zeros(keys)                 # used in the layer's latest run
            self._next_term = self._rate_term.copy()         # expected idle time term per key (layers)
            self._next_scores = self._next_q0 = None

    def _record_layer_use(self, layer):
        lo = layer * self.experts
        used = np.zeros(self.experts)
        used[[key[1] for key in self._layer_used]] = 1.0
        self._layer_used.clear()
        count = self.use_decay * self._use_count[lo:lo + self.experts] + used
        runs = self.use_decay * self._layer_runs[layer] + 1
        self._use_count[lo:lo + self.experts] = count
        self._layer_runs[layer] = runs
        self._prev_used[lo:lo + self.experts] = used > 0
        rate = (count + USE_RATE_PRIOR_WEIGHT * USE_RATE_PRIOR) / (runs + USE_RATE_PRIOR_WEIGHT)
        self._rate_term[lo:lo + self.experts] = self.layers * (1.0 / rate - 1.0)
        if self.next_rule:
            block = slice(lo, lo + self.experts)
            term = self._rate_term[block]
            if self._next_scores is not None:
                # This layer has run: its experts' next chance is the next pass.
                w = self.next_combiner
                q = 1.0 / (1.0 + np.exp(-(w[0] + w[1] * self._next_scores[block] + w[2] * used
                                          + w[3] * self._rate[block] + w[4] * self._used_last[block])))
                term = self.layers * (1.0 - q) / rate
            self._next_term[block] = term
            self._rate[block] = rate
            self._used_last[block] = used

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
        if (scores is not None and self.prefetch_combiner is not None and self.predicted_per_layer
                and self.eviction_rule == 'enu' and not self.next_rule):
            if not self.cache.resident:
                self._reset_use_rates()  # same reset as below: a cold pool starts with no history
            w = self.prefetch_combiner
            rate = (self._use_count + USE_RATE_PRIOR_WEIGHT * USE_RATE_PRIOR) / (self._layer_runs[self._layer_of] + USE_RATE_PRIOR_WEIGHT)
            combined = w[0] + w[1] * scores + w[2] * rate.reshape(self.layers, self.experts)
            scores = np.where(self._prev_used.reshape(self.layers, self.experts), scores, combined)
        self.scores = scores
        self.selected = set()
        start = perf_counter_ns()
        self._selected_layers = self._selected_ties = None
        loads_so_far = self.metrics['mandatory_loads'] + self.metrics['speculative_loads']
        if self._pass_start_loads is not None and loads_so_far >= self._pass_start_loads:
            self._previous_pass_loads = loads_so_far - self._pass_start_loads
        else:
            self._previous_pass_loads = None                 # first pass, or counters were reset between requests
        self._pass_start_loads = loads_so_far
        gated = (self.prefetch_min_pass_loads is not None and self._previous_pass_loads is not None
                 and self._previous_pass_loads < self.prefetch_min_pass_loads)
        if gated and scores is not None and self.predicted_per_layer:
            self.metrics['prefetch_gated_passes'] = self.metrics.get('prefetch_gated_passes', 0) + 1
        elif scores is not None and self.predicted_per_layer and self.plan_fast:
            self._select_fast(scores)
        elif scores is not None and self.predicted_per_layer:   # nothing to select with a zero budget
            for layer in range(self.layers):
                # Legacy protocols favor residency; new trained heads specify
                # expert_id to reproduce the offline deterministic ranking.
                ranked = sorted(range(self.experts), key=lambda e: (
                    -scores[layer, e],
                    (layer, e) not in self.cache.resident if self.score_tie_rule == 'resident' else False, e))
                chosen = ranked[:self.predicted_per_layer]
                if self.prefetch_min_score is not None:
                    chosen = [e for e in chosen if scores[layer, e] >= self.prefetch_min_score]
                self.selected.update((layer, e) for e in chosen)
        self.metrics['prediction_ranking_ns'] += perf_counter_ns()-start
        if xt.active():
            xt.emit('scheduler.selection', __name__, payload={'selected':sorted(self.selected),
                'tie_break':'score,resident,expert_id', 'lookahead':self.lookahead})
        if self.eviction_rule == 'enu':
            if not self.cache.resident:
                self._reset_use_rates()  # a cold pool starts with no history
            self._layer_used.clear()
            self._selected_mask = None
            if self.next_rule:
                self._next_scores = self._next_q0 = None
                self._next_term = self._rate_term.copy()
                next_scores = None
                if self.next_combiner is not None and self.dual_next_scores is not None:
                    next_scores = np.asarray(self.dual_next_scores, dtype=np.float64).reshape(-1)
                    if next_scores.shape != (self.layers * self.experts,) or not np.isfinite(next_scores).all():
                        raise ValueError('Expected finite (layers, experts) next-pass scores')
                elif scores is not None and self.next_combiner is not None:
                    if self.predicted_per_layer:
                        raise RuntimeError('Next-pass scores must not drive prefetch')
                    next_scores = scores.reshape(-1)
                if next_scores is not None:
                    w = self.next_combiner
                    self._next_scores = next_scores
                    # Layers still to run: not-used-this-pass case of the next-pass estimate.
                    self._next_q0 = 1.0 / (1.0 + np.exp(-(w[0] + w[1] * self._next_scores
                                                          + w[3] * self._rate + w[4] * self._used_last)))
                    unused_now = 1.0 - self._rate
                    if self.evict_pass_scores is not None and scores is not None and self.dual_next_scores is not None:
                        now = scores.reshape(-1)
                        if self.evict_pass_scores == 'sigmoid':
                            unused_now = 1.0 - 1.0 / (1.0 + np.exp(-now))
                        elif self.evict_pass_scores == 'positive':
                            unused_now = (now <= 0).astype(np.float64)
                        else:
                            raise ValueError('evict_pass_scores must be None, sigmoid or positive')
                    self._next_term = self.layers * unused_now * (1.0 + (1.0 - self._next_q0) / self._rate)
            if self.selected:
                self._selected_mask = np.zeros(self.layers * self.experts, dtype=bool)
                self._selected_mask[[l * self.experts + e for l, e in self.selected]] = True
        self.dual_next_scores = None
        self.active, self.current = True, 0
        self.belady_group_index = 0
        self.cache.tracker.begin_pass()
        backend=self.cache.transfer_backend
        if backend is not None and backend.metrics is not None:
            backend.metrics.pass_boundary(self.cache.tracker.pass_id,'begin')
        self.prepared = False
        self._advance_at_begin = True
        try:
            self._advance()
        finally:
            self._advance_at_begin = False

    def _select_fast(self, scores):
        """The selection of begin_pass (same order: descending score, tie rule, expert ID), kept per layer in that order."""
        ids = np.arange(self.experts); floor = self.prefetch_min_score; resident = self.cache.resident
        per_layer, ties = [], []
        for layer in range(self.layers):
            row = scores[layer]
            if self.score_tie_rule == 'resident':
                absent = np.fromiter(((layer, e) not in resident for e in range(self.experts)), dtype=bool, count=self.experts)
                order = np.lexsort((ids, absent, -row))
            else:
                order = np.lexsort((ids, -row))
            chosen = order[:self.predicted_per_layer]
            if floor is not None:
                chosen = chosen[row[chosen] >= floor]
            per_layer.append([(layer, int(e)) for e in chosen])
            ties.append(len(np.unique(row[chosen])) < len(chosen))
        self._selected_layers, self._selected_ties = per_layer, ties
        self.selected = {key for keys in per_layer for key in keys}

    def _advance_fast(self):
        """_advance with the same decisions and counters: only the selected experts of the lookahead window are
        visited, and resident ones are filtered in one step. Not used while tracing."""
        start = perf_counter_ns()
        lo, hi = self.current, min(self.current + self.lookahead, self.layers)
        window = self._selected_layers[lo:hi] if self._selected_layers is not None else []
        self.protected = {key for keys in window for key in keys}
        self.metrics['protection_rebuild_ns'] += perf_counter_ns()-start
        start = perf_counter_ns()
        resident = self.cache.resident
        todo = []; examined = 0
        for offset, keys in enumerate(window):
            examined += len(keys)
            if self._selected_ties[lo + offset]:
                # Equal scores: the original order puts resident experts first, then expert ID.
                keys = sorted(keys, key=lambda k: (-self.scores[k], k not in resident, k[1]))
            todo.extend(key for key in keys if key not in resident)
        self.metrics['candidate_sort_ns'] += perf_counter_ns()-start
        # A victim is never a selected expert of a layer still to run, so no later candidate's residency changes
        # while this loop admits earlier ones: counting the resident ones up front equals the original loop.
        self.metrics['candidates_examined'] += examined
        self.metrics['skipped_resident'] += examined - len(todo)
        if self.prefetch_rate is not None:
            limit = self.prefetch_burst if self._advance_at_begin and self.prefetch_burst is not None else self.prefetch_rate
            todo = sorted(todo, key=lambda k: (-self.scores[k], k))[:limit] if self._advance_after_demand else []
        from .transfer_lifecycle import WouldBlock
        for key in todo:
            victim = None
            if self.cache.full_for(key):
                self._victim_for = key
                victim = self._victim(mandatory=False)
                if victim is None:
                    self.metrics['skipped_no_victim'] += 1
                    continue
                if self._value(victim) >= self._value(key):
                    self.metrics['skipped_lower_value'] += 1
                    continue
            try:
                self._admit(key, victim, 'speculative')
            except WouldBlock:
                self.metrics['skipped_no_victim'] += 1
                continue
            self.metrics['predicted_experts_admitted'] += 1
            self.metrics['speculative_loads'] += 1
            self.metrics['speculative_bytes'] += self.cache.store.slot_bytes

    def _check(self, layer):
        if not self.active or layer != self.current or layer >= self.layers:
            raise RuntimeError("Layers must execute once, in order, inside a pass")

    @measured_planning
    def prefetch_before_pass(self, prediction_scores):
        """Use the same admission policy during drafting, without starting a pass.

        Previous readers have released; backend events still protect slot reuse.
        The eventual native pass retains its ordinary identity/fallback checks.
        """
        if self.active or self.locked:
            raise RuntimeError('Early prefetch requires an inactive scheduler')
        scores = np.asarray(prediction_scores, dtype=np.float64)
        if scores.shape != (self.layers, self.experts) or not np.isfinite(scores).all():
            raise ValueError('Invalid early prediction')
        before = {k:getattr(self,k,None) for k in ('scores','selected','current','protected')}
        try:
            self.scores, self.current = scores, 0
            self.selected = set()
            for layer in range(self.layers):
                ids = np.argsort(-scores[layer], kind='stable')[:self.predicted_per_layer]
                self.selected.update((layer,int(e)) for e in ids)
            self._advance()
        finally:
            for key,value in before.items():
                setattr(self,key,value)

    def _value(self, key):
        # Scores are uncalibrated: compare only within a layer. Earlier layer
        # deadlines outrank any later layer, regardless of score magnitude.
        if key not in self.selected or key[0] < self.current:
            return (0, 0, 0.)
        return (1, -key[0], float(self.scores[key]))

    @measured_component('victim_selection_ns')
    def _victim(self, *, mandatory):
        self.metrics['victim_selection_calls'] += 1
        full_trace = getattr(self, 'full_trace', None)
        if full_trace is not None and full_trace.mode == 'replay' and self.eviction_policy == 'belady':
            start = perf_counter_ns()
            victim = full_trace.victim(self, mandatory)
            elapsed = perf_counter_ns() - start
            self.metrics['belady_lookup_ns'] += elapsed
            self.metrics['belady_lookup_calls'] += 1
            full_trace.stats['lookups'] += 1
            full_trace.stats['lookup_ns'] += elapsed
            if victim is NO_CANDIDATE:      # same answer as the default rule when every resident is locked/protected
                return None
            if victim is not None:
                return victim
            # Trace exhausted or misaligned: count it and use the default rule for the rest of the request.
            self.metrics['belady_fallback_calls'] += 1
            full_trace.stats['fallbacks'] += 1
            full_trace.valid = False
            self.eviction_policy = 'default'
            try:
                return self._victim(mandatory=mandatory)
            finally:
                self.eviction_policy = 'belady'
        paged = getattr(self.cache, 'pages', 1) > 1
        if paged and (self.eviction_policy == 'belady' or self._victim_for is None):
            raise RuntimeError('Paged pool needs the default policy and the key being admitted')
        # Paged pool: only residents of the admitted key's page are candidates.
        recency = (self.cache.page_recency[self.cache.store.page_of(self._victim_for)]
                   if paged else self.cache.recency)
        if self.eviction_rule == 'enu':
            mask = self.cache.resident_mask.copy()
            if int(mask.sum()) != len(self.cache.resident):
                raise RuntimeError('Residency bitmap diverged from the cache')
            for layer, expert in self.locked:
                mask[layer * self.experts + expert] = False
            if self._selected_mask is not None:
                mask &= ~(self._selected_mask & (self._layer_of >= self.current))
            if not mandatory and self.prefetch_rate is not None and 0 < self.current <= self.layers:
                lo = (self.current - 1) * self.experts          # the layer that just ran: keep what its kernel reads
                mask[lo:lo + self.experts] &= ~self._prev_used[lo:lo + self.experts]
            if paged:
                mask &= self._page_masks[self.cache.store.page_of(self._victim_for)]
            if mask.any():
                current = min(self.current, self.layers - 1)
                if self.next_rule:
                    score = self._distance[current] + self._next_term
                    if self._next_q0 is not None:
                        # The running layer's unused experts wait for the next pass too.
                        lo = current * self.experts; block = slice(lo, lo + self.experts)
                        score[block] = self.layers + self.layers * (1.0 - self._next_q0[block]) / self._rate[block]
                else:
                    score = self._distance[current] + self._rate_term
                index = int(np.where(mask, score, -np.inf).argmax())
                self.metrics['victim_candidates_examined'] += int(mask.sum())
                return (index // self.experts, index % self.experts)
        elif self.eviction_policy != 'belady':
            # Fast path, same answer as the full minimum below: an unlocked,
            # unprotected resident whose value is zero sorts before every other
            # candidate, and among those the oldest touch wins. recency is kept
            # oldest-first and its clock values are unique, so the first match
            # is that minimum. Fall through to the full scan when none exists.
            examined = 0
            for key in recency:
                examined += 1
                if key in self.locked or key in self.protected:
                    continue
                if key in self.selected and key[0] >= self.current:
                    continue
                self.metrics['victim_candidates_examined'] += examined
                return key
        candidates = set(recency if paged else self.cache.resident) - self.locked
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
        if self.plan_fast and not xt.active():
            return self._advance_fast()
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
            if self.cache.full_for(key):
                self._victim_for = key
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
        self._advance_after_demand = False   # this call precedes the layer's own loads
        try:
            self._advance()
        finally:
            self._advance_after_demand = True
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
        if len(required) > self.cache.group_capacity:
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
                if self.cache.full_for(key):
                    self._victim_for = key
                    victim = self._victim(mandatory=True)
                    if victim is None:
                        raise RuntimeError("No evictable slot")
                self._admit(key, victim, 'mandatory')
                self.metrics['mandatory_loads'] += 1
                self.metrics['mandatory_bytes'] += self.cache.store.slot_bytes
            self.used.add(key)
            self.cache.tracker.demand(key)
        if self.eviction_rule == 'enu':
            self._layer_used.update(keys)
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
        if self.eviction_rule == 'enu':
            self._record_layer_use(layer_id)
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
        self._selected_layers = self._selected_ties = None
        self.scores = None
