"""Trace-driven residency simulation using the live scheduler and cache code.

The real ResidencyScheduler/ExpertCache run over 1-element CPU tensors, so
admission, protection, victim choice and load accounting are exactly the live
policy's. Recorded routing is replayed; this is valid because every policy is
lossless (routing never depends on residency). Token grouping replicates
residency.execution.execute_routed.

Latency is NOT measured here: `model_ms` applies the midterm's fitted linear
cost model (ms per mandatory load, ms per speculative load) to the counts.

Approximations (documented in README.md): no prefill passes, cold cache at
each request and at each missing verification pass, no copy/compute timing or
FIFO effects, no predictor compute cost.
"""
import os
from collections import Counter

import numpy as np
import torch

from residency.cache import ExpertCache, TorchExpertStore
from residency.scheduler import ResidencyScheduler

from .predictors import EXPERTS, LAYERS, adaptive_depth, check_routing

EXPERT_BYTES = 9_437_184  # Qwen3-30B-A3B BF16 routed expert (gate/up + down)
# Midterm cost model (reports/midterm/figures/cost_model.json), per capacity.
COST_MODEL_MS = {8: (0.7347744844337404, 0.6468389072595032),
                 64: (0.708850246389779, 0.6285593127891508)}


class LayerAheadScheduler(ResidencyScheduler):
    """Live scheduler plus causal per-layer score replacement (SPICE re-anchoring).

    update='replace' (SPICE as published): each re-anchoring replaces a layer's
    selection, so experts chosen by an earlier anchor lose protection.
    update='union': experts chosen by any earlier anchor in this pass stay
    selected, so a prefetch already issued is never abandoned (up to
    l_max * K selected experts per layer). Pass-start selections are replaced
    in both modes.
    """

    update = 'replace'

    def begin_pass(self, *args, **kwargs):
        self._ahead = {}
        return super().begin_pass(*args, **kwargs)

    def set_layer_predictions(self, first_layer, scores, keep):
        """Replace rows first_layer..; only the first `keep` rows get a new selection.

        Rows beyond `keep` (past SPICE's confident depth) get no new selection;
        with update='replace' they lose any previous one until re-anchored.
        """
        scores = np.asarray(scores, dtype=np.float64)
        if getattr(self, 'scores', None) is None:
            raise RuntimeError('Begin the pass with pass-start scores')
        if not self.active or first_layer <= self.current or self.prepared:
            raise RuntimeError('Only layers after the current, unprepared layer may be updated')
        if scores.ndim != 2 or scores.shape[1] != self.experts or first_layer + len(scores) > self.layers:
            raise ValueError('Invalid score rows')
        if not np.isfinite(scores).all() or not 0 <= keep <= len(scores):
            raise ValueError('Invalid scores or keep')
        if self.update not in ('replace', 'union'):
            raise ValueError("update must be 'replace' or 'union'")
        for offset, row in enumerate(scores):
            layer = first_layer + offset
            self.scores[layer] = row
            self.selected -= {(layer, e) for e in range(self.experts)}
            chosen = self._ahead.get(layer, set()) if self.update == 'union' else set()
            if offset < keep:
                ranked = sorted(range(self.experts), key=lambda e: (-row[e], e))
                chosen = chosen | set(ranked[:self.predicted_per_layer])
            self._ahead[layer] = chosen
            self.selected.update((layer, e) for e in chosen)


def token_groups(rows, capacity):
    """Greedy in-order token groups whose expert union fits; as execute_routed."""
    if any(len(set(row)) > capacity for row in rows):
        raise ValueError('Cache must fit a complete token')
    groups, start = [], 0
    while start < len(rows):
        end, needed = start, set()
        while end < len(rows) and len(needed | set(rows[end])) <= capacity:
            needed.update(rows[end])
            end += 1
        groups.append(sorted(needed))
        start = end
    return groups


def _store(capacity):
    weights = {(l, e): (torch.zeros(1),) for l in range(LAYERS) for e in range(EXPERTS)}
    return TorchExpertStore(weights, capacity * 4, device='cpu', pin_memory=False)


def simulate(routing, segments, *, capacity, pass_scores=None, layer_ahead=None,
             lookahead=4, predicted_per_layer=8, l_min=2, tau=0.7, update='replace',
             prefetch_min_score=None, adaptive=None, eviction_rule=None, eviction_decay=None,
             per_segment=False, scheduler_cls=None, setup=None, pre_pass=None):
    """Replay passes; return load/hit counts summed over all segments.

    routing: (n, 3, 48, 8). segments: iterables of row indices; each starts cold.
    pass_scores: (n, 48, 128) scores given at pass start, or None (demand).
    scheduler_cls/setup/pre_pass: opt-in hooks (a ResidencyScheduler subclass; setup(scheduler, segment_index) after
    construction; pre_pass(scheduler, row) before each begin_pass). All None keeps the original behaviour.
    layer_ahead: predictor with .predict(anchor, observed) -> (scores, conf);
    requires pass_scores for layers no anchor covers (SPICE uses a prior).
    """
    routing = check_routing(routing)
    overrides = sorted(k for k in os.environ if k.startswith('VPR_'))
    if overrides:
        # The scheduler reads VPR_* switches (e.g. lookahead, fast planning) from the
        # environment; they would silently change the policy every row is compared under.
        raise RuntimeError(f'Unset scheduler environment overrides before simulating: {overrides}')
    if layer_ahead is not None and pass_scores is None:
        raise ValueError('Layer-ahead prediction needs pass-start scores')
    if pass_scores is not None and np.shape(pass_scores) != (len(routing), LAYERS, EXPERTS):
        raise ValueError('pass_scores must be (n, 48, 128)')
    store = _store(capacity)
    totals, depths = Counter(), Counter()
    per = []                                 # opt-in: (mandatory, speculative, passes) loads of every segment
    for index, segment in enumerate(segments):
        cache = ExpertCache(store)
        saved = {k: os.environ.get(k) for k in ('VPR_EVICTION_RULE', 'VPR_EVICTION_DECAY')}
        if eviction_rule is not None:        # opt-in expected-next-use eviction ('enu'); default LRU untouched
            os.environ['VPR_EVICTION_RULE'] = eviction_rule
            if eviction_decay is not None:
                os.environ['VPR_EVICTION_DECAY'] = str(eviction_decay)
        try:
            scheduler = (scheduler_cls or LayerAheadScheduler)(cache, layers=LAYERS, experts=EXPERTS, lookahead=lookahead,
                                            predicted_per_layer=predicted_per_layer)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        if adaptive is not None:             # opt-in adaptive admission; config or callable(segment_index) -> config
            from residency.adaptive import install
            install(scheduler, adaptive(index) if callable(adaptive) else adaptive)
        scheduler.score_tie_rule = 'expert_id'
        if setup is not None:
            setup(scheduler, index)
        scheduler.update = update
        if prefetch_min_score is not None:   # drop selected experts scoring below this (per layer)
            scheduler.prefetch_min_score = float(prefetch_min_score)
        for row in segment:
            if pre_pass is not None:
                pre_pass(scheduler, row)
            scheduler.begin_pass(None if pass_scores is None else pass_scores[row])
            for layer in range(LAYERS):
                rows = routing[row, :, layer].tolist()
                # The router output of `layer` exists before its experts run,
                # so a target-side predictor may anchor here (causal).
                if layer_ahead is not None and layer < LAYERS - 1:
                    scores, confidence = layer_ahead.predict(layer, routing[row, :, layer], row=row)
                    keep = adaptive_depth(confidence, l_min, tau)
                    depths[keep] += 1
                    scheduler.set_layer_predictions(layer + 1, scores, keep)
                scheduler.prepare_layer(layer)
                for group in token_groups(rows, cache.capacity):
                    scheduler.ensure_experts(layer, group)
                    scheduler.release_experts()
                scheduler.finish_layer(layer)
            scheduler.end_pass()
            totals['passes'] += 1
        counts = cache.tracker.counts
        totals['hits'] += cache.hits
        totals['misses'] += cache.misses
        totals['mandatory_loads'] += scheduler.metrics['mandatory_loads']
        totals['speculative_loads'] += scheduler.metrics['speculative_loads']
        totals['speculative_used'] += counts['speculative_unique_used']
        totals['segments'] += 1
        per.append((scheduler.metrics['mandatory_loads'], scheduler.metrics['speculative_loads'], len(segment)))
    result = summarize(totals, capacity, depths)
    if per_segment:
        result['segment_loads'] = per
    return result


def summarize(totals, capacity, depths=None):
    t = dict(totals)
    loads = t['mandatory_loads'] + t['speculative_loads']
    lookups = t['hits'] + t['misses']
    result = dict(t, capacity=capacity, loads=loads, h2d_bytes=loads * EXPERT_BYTES,
                  hit_rate=t['hits'] / lookups if lookups else 0.0,
                  speculative_unused=t['speculative_loads'] - t['speculative_used'],
                  prefetch_use_fraction=(t['speculative_used'] / t['speculative_loads']
                                         if t['speculative_loads'] else None),
                  loads_per_pass=loads / t['passes'] if t.get('passes') else 0.0)
    if depths:
        total = sum(depths.values())
        result['mean_confident_depth'] = sum(d * c for d, c in depths.items()) / total
    if capacity in COST_MODEL_MS:
        miss_ms, prefetch_ms = COST_MODEL_MS[capacity]
        coefficients = 'fitted at this capacity'
    else:
        miss_ms, prefetch_ms = COST_MODEL_MS[64]
        coefficients = 'extrapolated from the 64-slot fit (unvalidated at this capacity)'
    result['model_ms'] = miss_ms * t['mandatory_loads'] + prefetch_ms * t['speculative_loads']
    result['model_ms_per_pass'] = result['model_ms'] / t['passes'] if t.get('passes') else 0.0
    result['cost_model'] = dict(ms_per_mandatory_load=miss_ms, ms_per_speculative_load=prefetch_ms,
                                coefficients=coefficients, measured=False)
    return result
