"""Expert-demand predictors for the SPICE comparison. CPU-only, NumPy-only.

Routing follows the dataset layout: (passes, 3 positions, 48 layers, 8 experts).
Every fitted statistic uses training routing only; callers pass it explicitly.

Two families:
- whole-pass predictors produce (48, 128) scores before a pass starts (as our
  draft heads do): LayerPrior, previous-pass history, the ground-truth Oracle.
- layer-ahead predictors (SPICE-style) see the routing of layer a, which the
  target has already computed for all three positions, and score layers
  a+1 .. a+l_max with a per-layer confidence: AnchorRepeat, Transition.
"""
import numpy as np

LAYERS, EXPERTS, POSITIONS, TOPK = 48, 128, 3, 8


def check_routing(routing):
    routing = np.asarray(routing)
    if routing.ndim != 4 or routing.shape[1:] != (POSITIONS, LAYERS, TOPK):
        raise ValueError('Expected routing of shape (n, 3, 48, 8)')
    if not np.issubdtype(routing.dtype, np.integer) or routing.min() < 0 or routing.max() >= EXPERTS:
        raise ValueError('Routing must hold integer expert IDs in [0, 128)')
    if (np.diff(np.sort(routing, axis=-1), axis=-1) == 0).any():
        raise ValueError('Duplicate expert within one token')
    return routing


def occurrence_scores(routing):
    """(n, 3, 48, 8) -> (n, 48, 128) routed-occurrence counts per pass."""
    routing = check_routing(routing)
    counts = np.zeros((len(routing), LAYERS, EXPERTS), np.float32)
    for p in range(POSITIONS):
        ids = routing[:, p].astype(np.intp)
        # Experts are unique within a token, so put_along_axis never collides.
        np.put_along_axis(counts, ids, np.take_along_axis(counts, ids, axis=2) + 1, axis=2)
    return counts


class LayerPrior:
    """Per-layer routed-occurrence frequency over training passes (SPICE `layer_prior`)."""

    def fit(self, train_routing):
        counts = occurrence_scores(train_routing).sum(axis=0, dtype=np.float64)
        self.distribution = counts / counts.sum(axis=1, keepdims=True)  # each layer sums to 1
        return self

    def pass_scores(self, n):
        return np.broadcast_to(self.distribution, (n, LAYERS, EXPERTS)).astype(np.float32)

    def tie_break(self):
        # Strictly inside (0, 0.5): never outranks a whole routed occurrence.
        return 0.5 * self.distribution / self.distribution.max(axis=1, keepdims=True) * (1 - 1e-6)


def previous_pass_scores(routing, previous, prior):
    """Routed occurrences of the previous verification pass of the same request.

    previous[i] is the index of pass i's immediately preceding pass (from
    dataset_utils.history_links) or -1; such rows fall back to the prior.
    """
    routing = check_routing(routing)
    previous = np.asarray(previous)
    if previous.shape != (len(routing),) or previous.max(initial=-1) >= len(routing):
        raise ValueError('previous must index rows of routing')
    if (previous >= np.arange(len(routing))).any():
        raise ValueError('History must refer to an earlier row')
    scores = np.broadcast_to(prior.tie_break(), (len(routing), LAYERS, EXPERTS)).astype(np.float32)
    has = previous >= 0
    scores[has] += occurrence_scores(routing[previous[has]])
    return scores


def oracle_scores(routing):
    """Ground-truth top-8 ranking, identical to residency.oracle.ranked_scores."""
    from residency.oracle import ranked_scores
    routing = check_routing(routing)
    return np.stack([ranked_scores(r.transpose(1, 0, 2)) for r in routing]).astype(np.float32)


class AnchorRepeat:
    """SPICE `anchor_repeat`: reuse layer a's routed experts for every future layer.

    Expert IDs are not aligned across layers in general, so this mostly measures
    how much cross-layer ID locality exists. It has no confidence (always full depth).
    """

    def __init__(self, prior, l_max=6):
        self.prior, self.l_max = prior, l_max

    def predict(self, anchor, observed, row=None):
        observed = _observed(anchor, observed)
        depth = min(self.l_max, LAYERS - 1 - anchor)
        counts = np.zeros(EXPERTS, np.float32)
        np.add.at(counts, observed.ravel(), 1)
        layers = np.arange(anchor + 1, anchor + 1 + depth)
        scores = counts[None] + self.prior.tie_break()[layers].astype(np.float32)
        return scores, np.ones(depth, np.float32)


class Transition:
    """Per-token linear map from layer a's routed set to layer a+h presence, h = 1..l_max.

    A routing-only analog of SPICE's routing-history pathway (its
    `context_to_logits` is a linear map from routing context to router logits);
    no hidden states are used. For each (h, a), ridge regression from the
    8-hot vector x (experts at layer a) to the 8-hot vector y (experts at layer
    a+h) of the same token, fitted in closed form from co-occurrence counts:
    W = (Sxx + alpha I)^-1 Sxy with centered statistics and an intercept.

    p = clip(x W + b, 0, 1) estimates per-expert presence; it sums to about 8,
    so a token's confidence is its top-8 presence mass / 8 (expected Recall@8
    under the model), the counterpart of SPICE's thresholded top-k probability
    mass. Pass scores sum p over the three positions.
    """

    def __init__(self, prior, l_max=6, alpha=1.0):
        if l_max < 1 or alpha <= 0:
            raise ValueError('Need l_max >= 1 and positive alpha')
        self.prior, self.l_max, self.alpha = prior, l_max, alpha

    def fit(self, train_routing):
        routing = check_routing(train_routing)
        tokens = routing.reshape(-1, LAYERS, TOPK).astype(np.int64)
        n = len(tokens)
        present = np.zeros((LAYERS, EXPERTS))
        for layer in range(LAYERS):
            present[layer] = np.bincount(tokens[:, layer].ravel(), minlength=EXPERTS)
        mean = present / n
        self.weight = np.zeros((self.l_max, LAYERS, EXPERTS, EXPERTS), np.float32)
        self.bias = np.zeros((self.l_max, LAYERS, EXPERTS), np.float32)
        ridge = self.alpha * np.eye(EXPERTS)
        for a in range(LAYERS - 1):
            sxx = _pair_counts(tokens[:, a], tokens[:, a]) - n * np.outer(mean[a], mean[a])
            for h in range(1, min(self.l_max, LAYERS - 1 - a) + 1):
                sxy = _pair_counts(tokens[:, a], tokens[:, a + h]) - n * np.outer(mean[a], mean[a + h])
                weight = np.linalg.solve(sxx + ridge, sxy)
                self.weight[h - 1, a] = weight
                self.bias[h - 1, a] = mean[a + h] - mean[a] @ weight
        return self

    def presence(self, anchor, observed):
        """(depth, 3, 128) clipped per-position presence estimates."""
        observed = _observed(anchor, observed)
        depth = min(self.l_max, LAYERS - 1 - anchor)
        raw = self.weight[:depth, anchor][:, observed].sum(axis=2) + self.bias[:depth, anchor][:, None]
        return np.clip(raw, 0, 1)

    def predict(self, anchor, observed, row=None):
        p = self.presence(anchor, observed)
        confidence = np.sort(p, axis=-1)[..., -TOPK:].sum(axis=-1).mean(axis=1) / TOPK
        return p.sum(axis=1), confidence.astype(np.float32)

    def batch_scores(self, routing, horizon):
        """(n, 48, 128) scores at a fixed horizon; layers < horizon use the prior."""
        routing = check_routing(routing)
        if not 1 <= horizon <= self.l_max:
            raise ValueError('Horizon outside fitted range')
        scores = np.broadcast_to(self.prior.distribution, (len(routing), LAYERS, EXPERTS)).astype(np.float32)
        for layer in range(horizon, LAYERS):
            anchor = layer - horizon
            ids = routing[:, :, anchor, :].astype(np.intp)
            raw = self.weight[horizon - 1, anchor][ids].sum(axis=2) + self.bias[horizon - 1, anchor]
            scores[:, layer] = np.clip(raw, 0, 1).sum(axis=1)
        return scores


def _pair_counts(source, target):
    """Sum over tokens of outer(8-hot source, 8-hot target): (128, 128) counts."""
    index = (source[:, :, None] * EXPERTS + target[:, None, :]).ravel()
    return np.bincount(index, minlength=EXPERTS * EXPERTS).reshape(EXPERTS, EXPERTS).astype(np.float64)


def anchor_repeat_batch_scores(routing, prior, horizon):
    """(n, 48, 128) AnchorRepeat scores at a fixed horizon; layers < horizon use the prior."""
    if horizon < 1:
        raise ValueError('Horizon must be at least 1')
    counts = occurrence_scores(routing)
    scores = np.broadcast_to(prior.distribution, counts.shape).astype(np.float32)
    scores[:, horizon:] = counts[:, :LAYERS - horizon] + prior.tie_break()[horizon:].astype(np.float32)
    return scores


class PrecomputedLayerAhead:
    """Layer-ahead predictions computed elsewhere (SPICE draft, predict.py), indexed by local row.

    scores (n, LAYERS-1, l_max, EXPERTS), confidence (n, LAYERS-1, l_max); the
    anchor-a entry scores layers a+1 .. a+l_max.
    """

    def __init__(self, scores, confidence):
        if scores.ndim != 4 or scores.shape[1:2] != (LAYERS - 1,) or scores.shape[3] != EXPERTS:
            raise ValueError('scores must be (n, 47, l_max, 128)')
        if confidence.shape != scores.shape[:3]:
            raise ValueError('confidence must be (n, 47, l_max)')
        self.scores, self.confidence, self.l_max = scores, confidence, scores.shape[2]

    def predict(self, anchor, observed, row=None):
        if row is None:
            raise ValueError('Precomputed predictions need the pass row')
        depth = min(self.l_max, LAYERS - 1 - anchor)
        return (np.asarray(self.scores[row, anchor, :depth], np.float32),
                np.asarray(self.confidence[row, anchor, :depth], np.float32))

    def batch_scores(self, prior, horizon):
        """(n, 48, 128) scores at a fixed horizon; layers < horizon use the prior."""
        if not 1 <= horizon <= self.l_max:
            raise ValueError('Horizon outside predicted range')
        out = np.broadcast_to(prior.distribution, (len(self.scores), LAYERS, EXPERTS)).astype(np.float32)
        out[:, horizon:] = self.scores[:, :LAYERS - horizon, horizon - 1]
        return out


def adaptive_depth(confidence, l_min, tau):
    """SPICE rule: issue depth d, then stop once d >= l_min and confidence < tau."""
    if l_min < 1:
        raise ValueError('l_min must be at least 1')
    for depth, value in enumerate(confidence, start=1):
        if depth >= l_min and value < tau:
            return depth
    return len(confidence)


def _observed(anchor, observed):
    observed = np.asarray(observed)
    if not 0 <= anchor < LAYERS - 1:
        raise ValueError('Anchor must have at least one later layer')
    if observed.shape != (POSITIONS, TOPK) or not np.issubdtype(observed.dtype, np.integer):
        raise ValueError('Expected (3, 8) integer routing for the anchor layer')
    return observed.astype(np.intp)
