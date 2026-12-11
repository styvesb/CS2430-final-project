"""Recency-weighted request history, and its blend with the draft head.

History is causal: the label union Y of a request's EARLIER retained passes is observable (routing of
finished passes) before the current pass. Requests are the dataset's contiguous segments
(dataset_utils.request_segments: a missing verification pass starts a new segment, as in the cache replay).

ema_union(beta): h_t = sum_k beta^k Y_{t-1-k} / sum_k beta^k over the passes that exist.
  beta = 0 is the previous pass alone; beta -> 1 is the plain frequency over the request so far.
  First pass of a segment: no history, h = 0 (blend falls back to the draft head alone).
blend: score = draft_score + w * h. Draft scores come from regression on 0/1 labels, so they are on a
  probability-like scale and h is a frequency in [0, 1]; w and beta are tuned on validation only.
Related work this stands in for (we do not reimplement either): SeqMoE's history-conditioned prediction
needs pre-top-k router scores and a Mamba2 model we do not have; MoE-Infinity's request-level matching
is baselines/moeinf. This is a simple recency-weighted history baseline, not a reproduction of either.
"""
import numpy as np


def ema_union(labels, segments, beta):
    """(n, 48, 128) float32 causal recency-weighted union history for every row."""
    if not 0 <= beta < 1:
        raise ValueError('beta must be in [0, 1)')
    labels = np.asarray(labels)
    out = np.zeros(labels.shape, np.float32)
    for segment in segments:
        numerator = np.zeros(labels.shape[1:], np.float64)
        weight = 0.0
        for row in segment:
            out[row] = numerator / weight if weight else 0.0
            numerator = beta * numerator + labels[row]
            weight = beta * weight + 1.0
    return out


def blend(draft_scores, history, w):
    if w < 0:
        raise ValueError('w must be non-negative')
    return (np.asarray(draft_scores, np.float32) + np.float32(w) * np.asarray(history, np.float32))
