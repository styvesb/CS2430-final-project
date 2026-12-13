"""Learned time-to-next-use eviction (LTNU) for the ENU scheduler: features, training tables, scorer and scheduler (CPU only).

ENU ranks resident experts by d + L * E[N] where d is the layer distance to the key's next scheduled slot and N the number of
whole passes the key then sits idle; ENU guesses E[N] = 1/r - 1 from a decayed use rate r. Here two gradient-boosted
Poisson regressors predict E[N] from richer features that do not depend on the running layer:
  AHEAD model (layers that have not run in this pass; N = 0 if used in this pass),
  RAN model   (layers that already ran; N = idle passes after the next pass starts).
Features: layer, three decayed use rates, age, uses in the last four passes, use in this/the last pass, a global per-expert prior,
position in the request and the draft heads' scores (current-pass and next-pass ridge heads). Draft scores for training passes
are out-of-fold over topic families, so the scorer never sees a head's in-sample output.
"""
import numpy as np

from baselines.spice.simulate import LayerAheadScheduler

LAYERS, EXPERTS = 48, 128
KEYS = LAYERS * EXPERTS
PRIOR, PRIOR_WEIGHT = 16.3 / 128, 2.0
TOP_K = 32                                 # residents ranked per layer step before a full ranking is needed
CAP = 16                                   # passes; labels above are censored to this value
AGE_NEVER = 31
AHEAD_FEATURES = ('layer', 'r9', 'r5', 'r97', 'age', 'n4', 'used_last', 'prior', 'pos', 's_cur', 's_next')
RAN_FEATURES = ('layer', 'r9', 'r5', 'r97', 'age', 'n4', 'used_now', 'prior', 'pos', 's_next')
# v2 adds long-horizon rate, gap (periodicity) features and a request-topic score from the EMA of the draft states
V2_EXTRA = ('r99', 'gap_last', 'gap_mean', 'overdue', 'total_rate')
AHEAD_FEATURES_V2 = AHEAD_FEATURES + V2_EXTRA + ('s_topic',)
RAN_FEATURES_V2 = RAN_FEATURES + V2_EXTRA + ('s_topic',)
LAYER_OF = np.repeat(np.arange(LAYERS), EXPERTS)
POP4 = np.array([bin(i).count('1') for i in range(16)], np.float32)


class HistoryState:
    """Per-key request history, updated one layer block at a time (as the scheduler runs) or all at once (offline)."""

    def __init__(self, prior_freq, version='v1'):
        self.prior_freq = np.asarray(prior_freq, np.float32).reshape(-1)
        self.version = version
        self.reset()

    def reset(self):
        self.count9 = np.zeros(KEYS); self.count97 = np.zeros(KEYS)
        self.runs9 = np.zeros(LAYERS); self.runs97 = np.zeros(LAYERS)
        self.e5 = np.full(KEYS, PRIOR)
        self.last_use = np.full(KEYS, -10**6, np.int64)      # pass index of the latest use
        self.hist = np.zeros(KEYS, np.uint8)                 # bit i: used i+1 passes before the current one (4 bits)
        self.pass_no = 0                                     # index of the pass being run
        self.count99 = np.zeros(KEYS); self.runs99 = np.zeros(LAYERS)
        self.gap_last = np.full(KEYS, AGE_NEVER, np.float64); self.gap_mean = np.full(KEYS, AGE_NEVER, np.float64)
        self.total = np.zeros(KEYS); self.seen = np.zeros(LAYERS)

    def _rates(self, idx):
        layers = LAYER_OF[idx]
        r9 = (self.count9[idx] + PRIOR_WEIGHT * PRIOR) / (self.runs9[layers] + PRIOR_WEIGHT)
        r97 = (self.count97[idx] + PRIOR_WEIGHT * PRIOR) / (self.runs97[layers] + PRIOR_WEIGHT)
        return r9, r97

    def _age(self, idx):
        age = self.pass_no - self.last_use[idx]
        return np.where(age > 30, AGE_NEVER, age)

    def _extra(self, idx, age):
        layers = LAYER_OF[idx]
        r99 = (self.count99[idx] + PRIOR_WEIGHT * PRIOR) / (self.runs99[layers] + PRIOR_WEIGHT)
        overdue = np.minimum(age, AGE_NEVER) / (self.gap_mean[idx] + 1.0)
        total_rate = (self.total[idx] + PRIOR_WEIGHT * PRIOR) / (self.seen[layers] + PRIOR_WEIGHT)
        return np.stack([r99, self.gap_last[idx], self.gap_mean[idx], overdue, total_rate], 1)

    def ahead(self, idx, s_cur, s_next, s_topic=None):
        """Features of keys `idx` (not yet run in this pass), state as of the pass start."""
        r9, r97 = self._rates(idx)
        age = self._age(idx)
        n4 = np.unpackbits(self.hist[idx, None], axis=1)[:, 4:].sum(1)
        used_last = (self.hist[idx] & 1).astype(np.float32)
        out = np.stack([LAYER_OF[idx], r9, self.e5[idx], r97, age, n4, used_last, self.prior_freq[idx],
                        np.full(len(idx), self.pass_no), s_cur[idx], s_next[idx]], 1)
        if self.version == 'v2':
            out = np.concatenate([out, self._extra(idx, age), (np.zeros((len(idx), 1)) if s_topic is None else s_topic[idx, None])], 1)
        return out.astype(np.float32)

    def update(self, idx, used):
        """Layer finished: `used` (per key of idx) were used in this pass. idx is one whole layer block or all keys."""
        used = used.astype(np.float64)
        layers = np.unique(LAYER_OF[idx])
        fresh = used > 0
        gap = np.where(self.last_use[idx] > -10**5, self.pass_no - self.last_use[idx], AGE_NEVER)
        gap = np.minimum(gap, AGE_NEVER).astype(np.float64)
        valid = fresh & (gap < AGE_NEVER)                      # a second use: a gap exists
        first_gap = self.gap_last[idx] >= AGE_NEVER
        self.gap_mean[idx] = np.where(valid, np.where(first_gap, gap, 0.5 * self.gap_mean[idx] + 0.5 * gap), self.gap_mean[idx])
        self.gap_last[idx] = np.where(valid, gap, self.gap_last[idx])
        self.total[idx] += used; self.seen[layers] += 1
        self.count99[idx] = 0.99 * self.count99[idx] + used; self.runs99[layers] = 0.99 * self.runs99[layers] + 1
        self.count9[idx] = 0.9 * self.count9[idx] + used; self.count97[idx] = 0.97 * self.count97[idx] + used
        self.runs9[layers] = 0.9 * self.runs9[layers] + 1; self.runs97[layers] = 0.97 * self.runs97[layers] + 1
        self.e5[idx] = 0.5 * self.e5[idx] + 0.5 * used
        self.last_use[idx] = np.where(used > 0, self.pass_no, self.last_use[idx])
        self.hist[idx] = ((self.hist[idx] << 1) | (used > 0).astype(np.uint8)) & 0x0F   # bit 0 = this pass

    def ran(self, idx, used, s_next, s_topic=None):
        """Features of keys `idx` right after their layer ran in this pass (state already updated with `used`)."""
        r9, r97 = self._rates(idx)
        age = self._age(idx)
        n4 = np.unpackbits(self.hist[idx, None], axis=1)[:, 4:].sum(1)
        out = np.stack([LAYER_OF[idx], r9, self.e5[idx], r97, age, n4, used, self.prior_freq[idx],
                        np.full(len(idx), self.pass_no), s_next[idx]], 1)
        if self.version == 'v2':
            out = np.concatenate([out, self._extra(idx, age), (np.zeros((len(idx), 1)) if s_topic is None else s_topic[idx, None])], 1)
        return out.astype(np.float32)

    def ran_pair(self, s_next):
        """`ran` features of every key under both outcomes of the running pass, from the state at the pass start (v1 features only).
        Rows 0..KEYS-1: the key is not used in this pass; rows KEYS..2*KEYS-1: it is. Equal to `update` followed by `ran` for either
        outcome, because a layer's update touches only its own block, so the pass-start state of a block is its state when its layer ends."""
        assert self.version == 'v1'
        out = np.empty((2, KEYS, 10), np.float32)
        runs9 = (0.9 * self.runs9 + 1.0)[LAYER_OF]; runs97 = (0.97 * self.runs97 + 1.0)[LAYER_OF]
        age_idle = self.pass_no - self.last_use
        age_idle = np.where(age_idle > 30, AGE_NEVER, age_idle)
        for u in (0, 1):
            hist = ((self.hist << 1) | u) & 0x0F
            out[u, :, 0] = LAYER_OF
            out[u, :, 1] = (0.9 * self.count9 + u + PRIOR_WEIGHT * PRIOR) / (runs9 + PRIOR_WEIGHT)
            out[u, :, 2] = 0.5 * self.e5 + 0.5 * u
            out[u, :, 3] = (0.97 * self.count97 + u + PRIOR_WEIGHT * PRIOR) / (runs97 + PRIOR_WEIGHT)
            out[u, :, 4] = 0 if u else age_idle
            out[u, :, 5] = POP4[hist]
            out[u, :, 6] = u
            out[u, :, 7] = self.prior_freq
            out[u, :, 8] = self.pass_no
            out[u, :, 9] = s_next
        return out.reshape(2 * KEYS, 10)

    def end_pass(self):
        self.pass_no += 1


def next_use_labels(occ):
    """occ (T, 6144) bool of one request segment -> N_ahead (T, 6144), N_ran (T, 6144) int, -1 where censored below CAP."""
    T = len(occ)
    nxt = np.full((T + 1, KEYS), 10**6, np.int64)
    for t in range(T - 1, -1, -1):
        nxt[t] = np.where(occ[t], t, nxt[t + 1])
    ahead = nxt[:T] - np.arange(T)[:, None]
    ran = nxt[1:T + 1] - (np.arange(T)[:, None] + 1)
    remaining_ahead = T - np.arange(T)[:, None]; remaining_ran = T - 1 - np.arange(T)[:, None]
    def finish(n, remaining):
        n = np.where(n >= 10**5, np.where(remaining >= CAP, CAP, -1), np.minimum(n, CAP))
        return n.astype(np.int16)
    return finish(ahead, remaining_ahead), finish(ran, remaining_ran)


class LearnedEvictMixin:
    """ENU scheduler behaviour whose per-key expected idle passes come from the two scorers. Needs `configure_learned` and per-pass
    `set_pass_inputs(s_cur, s_next)`; plain ENU path is untouched when not configured. A pass that was not given inputs
    (`clear_pass_inputs`, e.g. a prefill or demand-only pass in the live system) uses plain ENU and leaves the history untouched.
    Mixed into LayerAheadScheduler for replay and, by `baselines.policy.learned_live`, into the live ResidencyScheduler."""

    learned = None

    def configure_learned(self, models, prior_freq, blend=None, version='v1', learned_admission=False, batched_ran=False):
        """models: (ahead_model, ran_model) with .predict(X) -> expected idle passes; blend: optional weight on the ENU estimate.
        batched_ran: score every key under both outcomes of the pass once at its start (one model call) and apply the history update
        once per pass, instead of a model call and update per layer. Identical estimates (v1 features, no learned admission)."""
        if batched_ran:
            assert version == 'v1' and not learned_admission and not any(getattr(m, 'needs_keys', False) for m in models)
        self.learned = dict(ahead=models[0], ran=models[1], blend=blend, admission=learned_admission, batched=batched_ran)
        self._used_pass = np.zeros(KEYS); self._ran_layers = []
        self.hs = HistoryState(prior_freq, version)
        self.s_cur = self.s_next = self.s_topic = None
        self._en_ahead = np.zeros(KEYS); self._en_ran = np.full(KEYS, 1.0 / PRIOR - 1.0)
        self._fresh = True
        self._inputs_ok = False
        self._ver = 0; self._score_key = None; self._ord = None; self._new = []

    def clear_pass_inputs(self):
        self._inputs_ok = False

    def set_pass_inputs(self, s_cur, s_next, s_topic=None, draft=None):
        self._inputs_ok = True
        self.draft = draft
        self.s_cur = np.asarray(s_cur, np.float32).reshape(-1); self.s_next = np.asarray(s_next, np.float32).reshape(-1)
        self.s_topic = None if s_topic is None else np.asarray(s_topic, np.float32).reshape(-1)
        self._fresh = True

    def _reset_use_rates(self):
        super()._reset_use_rates()
        if self.learned is not None:
            self.hs.reset(); self._en_ran = np.full(KEYS, 1.0 / PRIOR - 1.0); self._fresh = True; self._ver += 1
            self._used_pass[:] = 0; self._ran_layers = []

    def begin_pass(self, prediction_scores=None):
        if self.learned is not None and self.learned['admission'] and prediction_scores is not None:
            # admission probabilities = the learned scorer's P(used in this pass) given history and draft scores, not the draft alone
            if not self.cache.resident:
                self.hs.reset(); self._en_ran = np.full(KEYS, 1.0 / PRIOR - 1.0)
            self._start_pass()
            prediction_scores = self._p0.reshape(self.layers, self.experts)
        return super().begin_pass(prediction_scores)

    def _flush_history(self):
        """Batched mode: apply the history updates of the layers that ran in the previous pass (all of them unless it was aborted)."""
        if self._ran_layers:
            idx = np.concatenate([np.arange(l * EXPERTS, (l + 1) * EXPERTS) for l in sorted(self._ran_layers)])
            self.hs.update(idx, self._used_pass[idx])
            self._used_pass[idx] = 0; self._ran_layers = []

    def _start_pass(self):
        self._fresh = False; self._ver += 1
        idx = np.arange(KEYS)
        if self.learned['batched']:
            self._flush_history()
        for m in (self.learned['ahead'], self.learned['ran']):
            if getattr(m, 'needs_keys', False):
                m.set_draft(self.draft)
        feats = self.hs.ahead(idx, self.s_cur, self.s_next, self.s_topic)
        a = self.learned['ahead']
        if self.learned['admission']:
            self._en_ahead, self._p0 = a.predict_with_p0(feats)
        else:
            self._en_ahead = a.predict(feats, idx) if getattr(a, 'needs_keys', False) else a.predict(feats)
        if self.learned['batched']:
            both = self.learned['ran'].predict(self.hs.ran_pair(self.s_next))
            self._ran_idle, self._ran_used = both[:KEYS], both[KEYS:]

    def _record_layer_use(self, layer):
        if self.learned is None or not self._inputs_ok:
            return super()._record_layer_use(layer)
        if self._fresh:
            self._start_pass()
        lo = layer * EXPERTS; block = np.arange(lo, lo + EXPERTS)
        used = np.zeros(EXPERTS)
        used[[key[1] for key in self._layer_used]] = 1.0
        super()._record_layer_use(layer)
        if self.learned['batched']:
            self._used_pass[block] = used; self._ran_layers.append(layer)
            self._en_ran[block] = np.where(used > 0, self._ran_used[block], self._ran_idle[block])
            self._ver += 1
            return
        self.hs.update(block, used)
        feats = self.hs.ran(block, used, self.s_next, self.s_topic)
        r = self.learned['ran']
        self._en_ran[block] = r.predict(feats, block) if getattr(r, 'needs_keys', False) else r.predict(feats)
        self._ver += 1

    def end_pass(self):
        out = super().end_pass()
        if self.learned is not None and self._inputs_ok:
            if self.learned['batched']:
                self._flush_history()
            self.hs.end_pass()
        return out

    fast_victim = True       # False: the original full-vector argmax per eviction (kept as the reference for tests)

    def _admit(self, key, victim, kind):
        out = super()._admit(key, victim, kind)
        if self._ord is not None:
            self._new.append(key[0] * EXPERTS + key[1])
        return out

    def _scores(self, cur):
        """Victim score d + L * E[idle passes] for every key; cached until the pass state or the running layer changes."""
        if self._score_key != (cur, self._ver):
            en = np.where(LAYER_OF > cur, self._en_ahead, self._en_ran)
            b = self.learned['blend']
            if b is not None:
                r = 1.0 / (1.0 + self._rate_term / self.layers)
                en = (1 - b) * en + b * (1.0 / r - 1.0)
            self._score = self._distance[cur] + self.layers * en
            self._score_key = (cur, self._ver); self._ord = None
        return self._score

    def _victim(self, *, mandatory):
        if self.learned is None or not self._inputs_ok or self.eviction_rule != 'enu' or self.eviction_policy == 'belady':
            return super()._victim(mandatory=mandatory)
        paged = getattr(self.cache, 'pages', 1) > 1
        if paged and self._victim_for is None:
            return super()._victim(mandatory=mandatory)        # raises, as the base rule does
        self.metrics['victim_selection_calls'] += 1
        if self._fresh:
            self._start_pass()
        if not self.fast_victim or paged:        # paged pool: exact argmax restricted to the admitted key's page
            return self._victim_reference(mandatory)
        cur = min(self.current, self.layers - 1)
        score = self._scores(cur)
        rm = self.cache.resident_mask
        if self._ord is None:
            self._build_order(score, rm, TOP_K)
        order, sm, now, locked = self._ord, self._selected_mask, self.current, self.locked

        def search():
            n = len(order)
            while self._pos < n and not rm[order[self._pos]]:
                self._pos += 1                  # evicted since the order was built; a re-admission is in self._new
            best = None
            for j in range(self._pos, n):
                i = order[j]
                if rm[i]:
                    layer, expert = divmod(i, EXPERTS)
                    if (layer, expert) not in locked and not (sm is not None and sm[i] and layer >= now):
                        return i
            return best

        best = search()
        if best is None and not self._ord_full:        # the top candidates are all unusable: rank every resident
            self._build_order(score, rm, None)
            order = self._ord; best = search()
        for i in self._new:                 # admitted since the order was built (exact: same score vector)
            if rm[i]:
                layer, expert = divmod(i, EXPERTS)
                if (layer, expert) not in locked and not (sm is not None and sm[i] and layer >= now) \
                        and (best is None or (score[i], -i) > (score[best], -best)):
                    best = i
        if best is None:
            return super()._victim(mandatory=mandatory)
        return (best // EXPERTS, best % EXPERTS)

    def _build_order(self, score, rm, top_k):
        """Residents by (score descending, key index ascending); with top_k only those scoring at least the k-th highest
        (ties included, so the first usable entry is still exactly the argmax)."""
        res = np.flatnonzero(rm)
        sc = score[res]
        self._ord_full = top_k is None or len(res) <= top_k
        if not self._ord_full:
            threshold = np.partition(sc, len(res) - top_k)[len(res) - top_k]
            keep = sc >= threshold
            res, sc = res[keep], sc[keep]
        self._ord = res[np.argsort(-sc, kind='stable')].tolist()    # res is ascending: ties keep index order
        self._pos = 0; self._new = []

    def _victim_reference(self, mandatory):
        mask = self.cache.resident_mask.copy()
        if int(mask.sum()) != len(self.cache.resident):
            raise RuntimeError('Residency bitmap diverged from the cache')
        for layer, expert in self.locked:
            mask[layer * EXPERTS + expert] = False
        if self._selected_mask is not None:
            mask &= ~(self._selected_mask & (self._layer_of >= self.current))
        if getattr(self.cache, 'pages', 1) > 1:       # only residents of the admitted key's page (as the base ENU rule)
            mask &= self._page_masks[self.cache.store.page_of(self._victim_for)]
        if not mask.any():
            return super()._victim(mandatory=mandatory)
        cur = min(self.current, self.layers - 1)
        score = self._scores(cur)
        index = int(np.where(mask, score, -np.inf).argmax())
        self.metrics['victim_candidates_examined'] += int(mask.sum())
        return (index // EXPERTS, index % EXPERTS)


class LearnedEvictScheduler(LearnedEvictMixin, LayerAheadScheduler):
    pass
