"""Draft-informed eviction for the ENU rule: scheduler subclass and replay study (CPU only).

ENU evicts the resident key with the largest expected time to next use. With d the layers until the key's layer runs
(a full pass if it has run in this pass), r its decayed use rate, p the chance it is used in the *rest of this pass*
(only for layers that have not run yet) and q the chance it is used in the *next* pass, the expected time is

    T = L (1 - p) (1 + (1 - q) / r)    layers still to run in this pass
    T = L (1 - q) / r                  layers that already ran
    victim = argmax  d + T             (L = 48)

ENU is p = q = r. Draft information enters as p (calibrated pass-union probability from the draft head, optionally stacked
with the use history) and/or q (next-pass ridge head combined with the history by a logistic combiner), or as a hard
protection of experts the draft expects in the next layers. The class only changes which resident is evicted; admission
(`residency.adaptive`) is installed on top exactly as in the deployed policy.
"""
import numpy as np

from baselines.spice.simulate import LayerAheadScheduler


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class DraftEvictScheduler(LayerAheadScheduler):
    """ENU scheduler whose victim score can use per-pass draft probabilities. Set `ev` via `configure`."""

    ev = None

    def configure(self, *, q_weights=None, p_window=None, protect=None, qmix=False):
        """q_weights: logistic combiner [bias, next_score, used_now, rate, used_last] or None (q = rate);
        p_window: use p only for layers within the next p_window layers (None: all layers ahead);
        protect: (tau, k) never evict a key in the next k layers with p > tau;
        qmix: for layers still to run, q averages the combiner over 'used in this pass' with weight p (needs p)."""
        self.ev = dict(q_weights=None if q_weights is None else np.asarray(q_weights, np.float64), p_window=p_window, protect=protect, qmix=qmix)
        self.ev_p = self.ev_snext = None
        self._q = None
        self._q_stale = True

    def set_pass_inputs(self, p=None, s_next=None):
        self.ev_p = None if p is None else np.asarray(p, np.float64).reshape(-1)
        self.ev_snext = None if s_next is None else np.asarray(s_next, np.float64).reshape(-1)
        self._q_stale = True

    def _rate(self):
        return 1.0 / (1.0 + self._rate_term / self.layers)

    def _record_layer_use(self, layer):
        w = self.ev['q_weights'] if self.ev is not None else None
        if w is None:
            return super()._record_layer_use(layer)
        if self._q_stale:
            self._prepare_q()               # pass-start state, before this pass's first layer updates it
        lo = layer * self.experts; block = slice(lo, lo + self.experts)
        rate_before = 1.0 / (1.0 + self._rate_term[block] / self.layers)
        used_last = self._prev_used[block].astype(np.float64)
        super()._record_layer_use(layer)
        if self._q is not None:
            used = self._prev_used[block].astype(np.float64)
            s = self.ev_snext[block] if self.ev_snext is not None else 0.0
            self._q[block] = _sigmoid(w[0] + w[1] * s + w[2] * used + w[3] * rate_before + w[4] * used_last)

    def _prepare_q(self):
        """q for every key at the start of a pass: the combiner with used_now = 0 and the history as it stands."""
        self._q_stale = False
        w = self.ev['q_weights']
        if w is None:
            self._q = None
            return
        rate = self._rate(); s = self.ev_snext if self.ev_snext is not None else 0.0
        z = w[0] + w[1] * s + w[3] * rate + w[4] * self._prev_used.astype(np.float64)
        if self.ev['qmix'] and self.ev_p is not None:
            # layers that have not run: the chance this pass uses the key is p, which moves its next-pass chance
            self._q = self.ev_p * _sigmoid(z + w[2]) + (1.0 - self.ev_p) * _sigmoid(z)
        else:
            self._q = _sigmoid(z)

    def _victim(self, *, mandatory):
        ev = self.ev
        plain = ev is None or (ev['q_weights'] is None and self.ev_p is None and ev['protect'] is None)
        if self.eviction_rule != 'enu' or plain or self.eviction_policy == 'belady' or getattr(self.cache, 'pages', 1) > 1:
            return super()._victim(mandatory=mandatory)
        self.metrics['victim_selection_calls'] += 1
        if self._q_stale:
            self._prepare_q()
        mask = self.cache.resident_mask.copy()
        if int(mask.sum()) != len(self.cache.resident):
            raise RuntimeError('Residency bitmap diverged from the cache')
        for layer, expert in self.locked:
            mask[layer * self.experts + expert] = False
        if self._selected_mask is not None:
            mask &= ~(self._selected_mask & (self._layer_of >= self.current))
        cur = min(self.current, self.layers - 1)
        layer_of = self._layer_of
        if ev['protect'] is not None and self.ev_p is not None:
            tau, k = ev['protect']
            mask &= ~((layer_of > cur) & (layer_of <= cur + k) & (self.ev_p > tau))
        if not mask.any():                  # everything protected or locked: the base rule's fallback (mandatory loads)
            return super()._victim(mandatory=mandatory)
        L = self.layers
        r = self._rate(); q = self._q if self._q is not None else r
        ahead = layer_of > cur
        p = r
        if self.ev_p is not None:
            use = ahead if ev['p_window'] is None else ahead & (layer_of <= cur + ev['p_window'])
            p = np.where(use, self.ev_p, r)
        score = self._distance[cur] + np.where(ahead, L * (1.0 - p) * (1.0 + (1.0 - q) / r), L * (1.0 - q) / r)
        index = int(np.where(mask, score, -np.inf).argmax())
        self.metrics['victim_candidates_examined'] += int(mask.sum())
        return (index // self.experts, index % self.experts)
