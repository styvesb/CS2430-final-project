"""MoE-Infinity-style expert prediction from request-level activation matrices (EAMs).

Reference: Xue et al., "MoE-Infinity" (arXiv 2401.14361, Sec. 4.3-4.5) and the released code
(github.com/EfficientMoE/MoE-Infinity, moe_infinity/memory/expert_tracer.py `find_most_similar`,
expert_predictor.py `predict`, read 2026-12-10). The code is followed literally:

- EAM: (layers, experts) matrix of raw routed-token counts accumulated over a request.
- EAMC: a collection of finished requests' EAMs. Here: the final EAM of every TRAINING request,
  fixed (the original is capacity-bounded and updated online with least-accessed replacement).
- Match (`find_most_similar(matrix, layer_idx)`): the running request's EAM is L1-normalised per
  layer; stored EAMs have layers 0..layer_idx replaced by a uniform vector and are L1-normalised
  per layer; distance = 1 - mean over layers of the per-layer cosine similarity; top-1 match.
  The query is NOT masked, but every candidate's masked layers are identical, so they add the same
  constant to every candidate: only layers > layer_idx decide the match, and for those the query
  holds only the request's HISTORY (earlier passes). Routing observed inside the current pass
  therefore never changes which EAM is matched; re-matching at a later layer only drops layers
  from the comparison. (The paper text describes matching the partial EAM; the code is what we follow.)
- Prediction (`predict`): matched raw counts, rows < layer_idx zeroed, rows l >= layer_idx scaled by
  (counts + 1e-8) * (1 - (l - layer_idx) / (L + 1)). Every future expert is queued by that value.

Adaptations (state them with any result):
- The original has no pass-start prediction (its first call follows layer 0). We add one as
  layer_idx = -1 (nothing masked, weight 1 - (l + 1) / (L + 1)); it is the whole-pass analogue of
  our draft heads, available before the pass.
- A request's first pass has no history (query all zero; the original's argmin would return slot
  0 arbitrarily). We fall back to the training layer prior there.
- Counts cover retained verification passes only (3 positions each, rejected candidates included);
  prefill is not in the dataset (the original tracks prefill and decode separately).
- The original's prefetch queue is unbounded and its eviction is its own; here the shared
  scheduler (K=8 per layer, lookahead window 4, shared eviction) is used for every policy.
CPU / NumPy only. No draft hidden states are used.
"""
import numpy as np

LAYERS, EXPERTS = 48, 128
COS_EPS = 1e-6


def decay(layer, anchor, layers=LAYERS):
    """MoE-Infinity layer_decay_func: -1 / (L + 1) * (layer - anchor) + 1."""
    return -1.0 / (layers + 1) * (np.asarray(layer) - anchor) + 1.0


def unit_rows(counts):
    """Per-layer L1 normalise (zero rows stay zero) then L2 normalise: dot products are cosines."""
    counts = np.asarray(counts, np.float64)
    total = counts.sum(axis=-1, keepdims=True)
    p = np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)
    norm = np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), COS_EPS)
    return (p / norm).astype(np.float32)


def request_matrices(occurrences, segments):
    """Final EAM per request: occurrences (n, 48, 128) routed-token counts per pass."""
    return np.stack([occurrences[np.asarray(s)].sum(axis=0) for s in segments if len(s)]).astype(np.float32)


def history_before_pass(occurrences, segments):
    """(n, 48, 128): counts of the same request's EARLIER passes only (causal request-level EAM)."""
    history = np.zeros_like(occurrences, dtype=np.float32)
    for segment in segments:
        running = np.zeros(occurrences.shape[1:], np.float32)
        for row in segment:
            history[row] = running
            running = running + occurrences[row]
    return history


class EAMC:
    def __init__(self, matrices, prior_distribution):
        matrices = np.asarray(matrices, np.float32)
        if matrices.ndim != 3 or matrices.shape[1:] != (LAYERS, EXPERTS) or not len(matrices):
            raise ValueError('Need (requests, 48, 128) EAMs')
        self.matrices, self.unit = matrices, unit_rows(matrices)
        self.prior = np.asarray(prior_distribution, np.float32)

    def match(self, history, batch=512):
        """Best EAM per (row, anchor): (n, 49) int, column a + 1 for anchor a in -1..47.

        Anchor a compares layers a+1..47 only (see module docstring); anchor 47 compares nothing
        and is never used. Ties go to the lowest EAMC index.
        """
        query = unit_rows(history)
        out = np.zeros((len(query), LAYERS + 1), np.int32)
        for start in range(0, len(query), batch):
            q = query[start:start + batch]
            running = np.zeros((len(q), len(self.unit)), np.float32)
            for layer in range(LAYERS - 1, -1, -1):
                running += q[:, layer] @ self.unit[:, layer].T
                out[start:start + batch, layer] = running.argmax(axis=1)   # anchor layer-1
        return out

    def scores(self, matched, anchor):
        """(n, 48 - (anchor+1), 128) for layers anchor+1..47: (count + 1e-8) * decay."""
        layers = np.arange(anchor + 1, LAYERS)
        weights = decay(layers, anchor).astype(np.float32)[None, :, None]
        return (self.matrices[matched][:, layers] + 1e-8) * weights


class MoEInfinity:
    """Wraps an EAMC with the history of the evaluation rows; whole-pass and layer-ahead views."""

    def __init__(self, eamc, history, l_max=6):
        history = np.asarray(history, np.float32)
        self.eamc, self.l_max = eamc, l_max
        self.has_history = history.sum(axis=(1, 2)) > 0
        self.matches = eamc.match(history)
        self._prior = eamc.prior

    def pass_scores(self):
        """(n, 48, 128) scores available before the pass (anchor -1); prior if no history."""
        scores = self.eamc.scores(self.matches[:, 0], -1)
        scores[~self.has_history] = self._prior[None]
        return scores.astype(np.float32)

    def predict(self, anchor, observed, row=None):
        """Layer-ahead interface of baselines.spice.simulate: layers anchor+1..anchor+depth.

        `observed` is accepted for interface compatibility and ignored, as in the original code.
        No confidence exists, so it is 1 (full depth, like AnchorRepeat).
        """
        if row is None or not 0 <= anchor < LAYERS - 1:
            raise ValueError('Need a pass row and an anchor with a later layer')
        depth = min(self.l_max, LAYERS - 1 - anchor)
        if self.has_history[row]:
            scores = self.eamc.scores(self.matches[row:row + 1, anchor + 1], anchor)[0, :depth]
        else:
            scores = self._prior[anchor + 1:anchor + 1 + depth]
        return scores.astype(np.float32), np.ones(depth, np.float32)

    def batch_scores(self, horizon):
        """(n, 48, 128): layer l scored by the match made at anchor l - horizon; earlier layers use
        the pass-start scores. For offline Recall metrics at a fixed horizon."""
        if not 1 <= horizon < LAYERS:
            raise ValueError('Horizon outside 1..47')
        scores = self.pass_scores()
        for layer in range(horizon, LAYERS):
            anchor = layer - horizon
            rows = self.eamc.matrices[self.matches[:, anchor + 1], layer]
            ranked = (rows + 1e-8) * np.float32(decay(layer, anchor))
            scores[self.has_history, layer] = ranked[self.has_history]
        return scores
