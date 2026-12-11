"""Opt-in adaptive admission for ResidencyScheduler (ideas 1, 3, 4 of the scheduler study).

Nothing here runs unless `install(scheduler, config)` is called; the default scheduler, its
planning code and every existing benchmark are unchanged, and `uninstall` restores them exactly.

What it adds (all on one scheduler instance, no subclass, so the live runner can switch it per request):

1. Cost-aware admission.  A prefetch costs C_p = cost_ratio * C_m (C_m = a demand miss; 0.887 from the
   midterm fit).  Prefetching expert e is worth it only if p(e) * C_m - C_p - p_victim * C_m > margin * C_m,
   i.e. p(e) - p_victim > cost_ratio + margin, where p is a CALIBRATED probability that the expert is used
   by this pass (the raw head scores are not probabilities) and p_victim is the chance the evicted resident
   is needed again (its calibrated score if it is still wanted this pass, otherwise a table fitted on
   training traces indexed by how many passes ago it was last used).  With a free slot p_victim = 0.
   The original value check (never evict something selected for an earlier deadline) is kept.
2. Capacity-aware window: `lookahead` in the config overrides the 4-layer window.
3. Online precision controller: after each pass the share of prefetches that turned out used is tracked
   (exponential average) and `margin` is nudged toward a target precision, within [margin_min, margin_max].

Limitations: replaces the non-fast `_advance` planning loop (the `plan_fast` host optimisation is not
used for admission); `prefetch_rate` limiting is not supported; execution tracing must be off.
"""
from dataclasses import dataclass, field, asdict
import json
from types import SimpleNamespace

import numpy as np

AGE_EDGES = (1, 2, 3, 4, 6, 10)       # buckets 0..5: age 1, 2, 3, 4-5, 6-9, 10+; bucket 6 = never used
NEVER = len(AGE_EDGES)               # reuse tables have NEVER + 1 = 7 entries


def age_bucket(age):
    """age = passes since the expert was last used, relative to the pass it would next be used in (>= 1); None = never."""
    if age is None:
        return NEVER
    for i, edge in enumerate(AGE_EDGES[1:]):
        if age < edge:
            return i
    return len(AGE_EDGES) - 1


class Calibrator:
    """Monotone map from a head's raw score to P(expert is used by the pass), by isotonic regression."""

    def __init__(self, x, y):
        self.x, self.y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        if len(self.x) < 2 or np.any(np.diff(self.x) <= 0) or np.any(np.diff(self.y) < -1e-12):
            raise ValueError('Calibrator needs increasing x and non-decreasing y')

    @classmethod
    def fit(cls, scores, hits, bins=256):
        scores = np.asarray(scores, np.float64).ravel(); hits = np.asarray(hits, np.float64).ravel()
        edges = np.unique(np.quantile(scores, np.linspace(0, 1, bins + 1)))
        which = np.clip(np.searchsorted(edges, scores, side='right') - 1, 0, len(edges) - 2)
        n = np.bincount(which, minlength=len(edges) - 1).astype(np.float64)
        s = np.bincount(which, weights=scores, minlength=len(edges) - 1)
        h = np.bincount(which, weights=hits, minlength=len(edges) - 1)
        keep = n > 0
        n, s, h = n[keep], s[keep] / n[keep], h[keep]       # s: mean score per bin
        # pool adjacent violators on (mean hit rate, weight n)
        value, weight, members = [], [], []
        for i in range(len(n)):
            value.append(h[i] / n[i]); weight.append(n[i]); members.append([i])
            while len(value) > 1 and value[-2] > value[-1]:
                w = weight[-2] + weight[-1]
                value[-2] = (value[-2] * weight[-2] + value[-1] * weight[-1]) / w
                weight[-2] = w; members[-2] += members[-1]
                del value[-1], weight[-1], members[-1]
        x, y = [], []
        for v, m in zip(value, members):
            x.append(float(np.average(s[m], weights=n[m]))); y.append(v)
        # strictly increasing x
        x = np.maximum.accumulate(np.asarray(x)); x += np.arange(len(x)) * 1e-9
        return cls(x, y)

    def __call__(self, scores):
        return np.interp(scores, self.x, self.y)       # clamps outside the fitted range

    def to_dict(self):
        return dict(x=self.x.tolist(), y=self.y.tolist())


@dataclass
class AdaptiveConfig:
    calibrator: Calibrator
    reuse_table: tuple                      # P(used | age bucket), NEVER + 1 entries
    cost_ratio: float = 0.887               # C_prefetch / C_miss (midterm fit: 0.629/0.709 at 64 slots)
    margin: float = 0.0                     # extra required net gain, in misses
    victim_weight: float = 1.0              # 0 ignores the victim's reuse probability
    lookahead: int | None = None            # None keeps the scheduler's window
    controller: dict | None = None          # dict(target, eta, smoothing, margin_min, margin_max, min_loads)
    name: str = 'adaptive'
    admission: bool = True                  # False: leave planning untouched (only eviction_rule / lookahead apply)
    eviction_rule: str | None = None        # 'lru' or 'enu' for this request; 'enu' needs a scheduler built with it

    def to_json(self):
        d = asdict(self); d['calibrator'] = self.calibrator.to_dict(); d['reuse_table'] = list(self.reuse_table)
        return json.dumps(d)

    @classmethod
    def from_json(cls, text):
        d = json.loads(text)
        d['calibrator'] = Calibrator(**d['calibrator']); d['reuse_table'] = tuple(d['reuse_table'])
        return cls(**d)


_PATCHED = ('_advance', 'begin_pass', 'end_pass', 'ensure_experts', '_ad')


def install(scheduler, config):
    """Patch one scheduler instance. Raises if the unsupported prototypes are active."""
    from . import execution_trace as xt
    from .transfer_lifecycle import WouldBlock
    if any(k in scheduler.__dict__ for k in _PATCHED):
        raise RuntimeError('Adaptive admission is already installed; uninstall first')
    if scheduler.prefetch_rate is not None:
        raise RuntimeError('Adaptive admission does not support prefetch_rate')
    if xt.active():
        raise RuntimeError('Adaptive admission does not support execution tracing')
    orig_lookahead = scheduler.lookahead if config.lookahead is not None else None
    if config.lookahead is not None:
        scheduler.lookahead = int(config.lookahead)
    orig_rule = scheduler.eviction_rule
    if config.eviction_rule is not None:
        if config.eviction_rule not in ('lru', 'enu'):
            raise ValueError("eviction_rule must be 'lru' or 'enu'")
        if config.eviction_rule == 'enu' and not hasattr(scheduler, '_distance'):
            raise RuntimeError("'enu' needs a scheduler built with VPR_EVICTION_RULE=enu")
        scheduler.eviction_rule = config.eviction_rule
    cfg = config
    reuse = np.asarray(cfg.reuse_table, np.float64)
    ctrl = cfg.controller
    st = SimpleNamespace(cfg=cfg, orig_rule=orig_rule, orig_lookahead=orig_lookahead, scores_ref=False, probs=None, by_layer=None, pass_no=0, last_used={}, margin=float(cfg.margin),
                         ema=None, loads0=scheduler.metrics['speculative_loads'],
                         used0=scheduler.cache.tracker.counts['speculative_unique_used'],
                         stats=dict(skipped_cost=0, skipped_victim_value=0, controller_updates=0))
    scheduler._ad = st
    if not cfg.admission:
        return st
    original = dict(begin_pass=scheduler.begin_pass, end_pass=scheduler.end_pass,
                    ensure_experts=scheduler.ensure_experts)

    def p_victim(key):
        if key in scheduler.selected and key[0] >= scheduler.current and scheduler.scores is not None:
            return float(st.probs[key])
        last = st.last_used.get(key)
        if last is None:
            return float(reuse[NEVER])
        # relative to the pass in which it would next run: this pass if its layer is still ahead, else the next
        age = st.pass_no - last + (0 if key[0] >= scheduler.current else 1)
        return float(reuse[age_bucket(max(age, 1))])

    def begin_pass(scores=None):
        st.pass_no += 1                      # before the original: its first planning call runs inside it
        original['begin_pass'](scores)

    def prepare_probabilities():
        # The original begin_pass plans before returning, so probabilities are built lazily on first use
        # per pass (begin_pass stores a fresh scores array each pass; None means a demand-only pass).
        if st.scores_ref is scheduler.scores:
            return
        st.scores_ref = scheduler.scores
        if scheduler.scores is None:
            st.probs = st.by_layer = None
            return
        st.probs = cfg.calibrator(scheduler.scores)
        st.by_layer = [[] for _ in range(scheduler.layers)]
        for key in scheduler.selected:
            st.by_layer[key[0]].append(key)

    def ensure_experts(layer_id, actual_expert_ids):
        result = original['ensure_experts'](layer_id, actual_expert_ids)
        for e in {int(x) for x in actual_expert_ids}:
            st.last_used[(layer_id, e)] = st.pass_no
        return result

    def end_pass():
        loads = scheduler.metrics['speculative_loads'] - st.loads0
        used = scheduler.cache.tracker.counts['speculative_unique_used'] - st.used0
        st.loads0 += loads; st.used0 += used
        if ctrl and loads >= ctrl.get('min_loads', 8):
            precision = min(1.0, used / loads)
            s = ctrl.get('smoothing', 0.7)
            st.ema = precision if st.ema is None else s * st.ema + (1 - s) * precision
            st.margin = float(np.clip(st.margin + ctrl['eta'] * (ctrl['target'] - st.ema),
                                      ctrl['margin_min'], ctrl['margin_max']))
            st.stats['controller_updates'] += 1
        return original['end_pass']()

    def advance():
        scheduler.metrics['advance_calls'] += 1
        prepare_probabilities()
        cur, hi = scheduler.current, min(scheduler.current + scheduler.lookahead, scheduler.layers)
        window = st.by_layer[cur:hi] if st.by_layer is not None else []
        scheduler.protected = {k for keys in window for k in keys}
        resident = scheduler.cache.resident
        threshold = cfg.cost_ratio + st.margin
        for keys in window:
            for key in sorted(keys, key=lambda k: (-scheduler.scores[k], k[1])):
                scheduler.metrics['candidates_examined'] += 1
                if key in resident:
                    scheduler.metrics['skipped_resident'] += 1
                    continue
                p = float(st.probs[key])
                if p <= threshold:
                    # The victim term is non-negative, so this candidate would fail the cost test whoever the victim
                    # is; skipping before the (costly under ENU) victim search changes no decision.
                    st.stats['skipped_cost'] += 1
                    continue
                victim = None
                if scheduler.cache.full_for(key):
                    scheduler._victim_for = key
                    victim = scheduler._victim(mandatory=False)
                    if victim is None:
                        scheduler.metrics['skipped_no_victim'] += 1
                        continue
                    if scheduler._value(victim) >= scheduler._value(key):
                        scheduler.metrics['skipped_lower_value'] += 1
                        st.stats['skipped_victim_value'] += 1
                        continue
                if p - (cfg.victim_weight * p_victim(victim) if victim is not None else 0.0) <= threshold:
                    st.stats['skipped_cost'] += 1
                    continue
                try:
                    scheduler._admit(key, victim, 'speculative')
                except WouldBlock:
                    scheduler.metrics['skipped_no_victim'] += 1
                    continue
                scheduler.metrics['predicted_experts_admitted'] += 1
                scheduler.metrics['speculative_loads'] += 1
                scheduler.metrics['speculative_bytes'] += scheduler.cache.store.slot_bytes

    scheduler.begin_pass, scheduler.end_pass, scheduler.ensure_experts = begin_pass, end_pass, ensure_experts
    scheduler._advance = advance
    return st


def uninstall(scheduler):
    """Remove every patch; the instance then runs the original code paths again."""
    st = scheduler.__dict__.get('_ad')
    if st is not None:
        scheduler.eviction_rule = st.orig_rule
        if st.orig_lookahead is not None:
            scheduler.lookahead = st.orig_lookahead
    for name in _PATCHED:
        scheduler.__dict__.pop(name, None)


def diagnostics(scheduler):
    st = scheduler.__dict__.get('_ad')
    if st is None:
        return None
    return dict(name=st.cfg.name, margin_now=st.margin, precision_ema=st.ema, **st.stats)
