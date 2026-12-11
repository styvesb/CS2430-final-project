"""Fit the calibrator and reuse table used by residency.adaptive (CPU).

Reuse table: from training traces only. For every (layer, expert) at every pass s of a request segment, the age
is s minus the pass it was last used in (a request's first use = never); the table is P(used in s | age bucket).
Calibrator: isotonic map from the head's raw score to P(expert in the pass union), on a held-out split.
`cross_fit_folds` splits requests so validation replay never uses a calibrator fitted on the same request.
"""
import numpy as np

from baselines.spice.predictors import occurrence_scores
from residency.adaptive import AGE_EDGES, NEVER, Calibrator, age_bucket

LAYERS, EXPERTS = 48, 128


def fit_reuse_table(routing, segments):
    """routing (n,3,48,8); segments: lists of row indices. Returns (table, counts) over NEVER+1 buckets."""
    used_counts = np.zeros(NEVER + 1); total = np.zeros(NEVER + 1)
    occ = occurrence_scores(routing) > 0                       # (n, 48, 128) union labels
    bucket_of_age = np.array([age_bucket(a) for a in range(1, 4096)] + [age_bucket(4096)])
    for segment in segments:
        last = np.full((LAYERS, EXPERTS), -10**9, np.int64)
        for step, row in enumerate(segment):
            age = np.where(last < 0, -1, step - last)          # -1 = never used in this segment
            bucket = np.where(age < 0, NEVER, bucket_of_age[np.clip(age, 1, 4096) - 1])
            used = occ[row]
            total += np.bincount(bucket.ravel(), minlength=NEVER + 1)
            used_counts += np.bincount(bucket.ravel(), weights=used.ravel(), minlength=NEVER + 1)
            last = np.where(used, step, last)
    table = np.where(total > 0, used_counts / np.maximum(total, 1), 0.0)
    return tuple(float(x) for x in table), dict(used=used_counts.tolist(), total=total.tolist())


def fit_calibrator(scores, labels, rows=None):
    s = scores if rows is None else scores[rows]
    y = labels if rows is None else labels[rows]
    return Calibrator.fit(s, y)


def cross_fit_folds(segments, folds=2):
    """Fold id per segment, alternating over requests in order (deterministic)."""
    return np.arange(len(segments)) % folds


def reliability(calibrator, scores, labels, bins=10):
    """Expected calibration error and per-bin (mean predicted, observed, n) of the calibrated probabilities."""
    p = calibrator(scores).ravel(); y = labels.ravel().astype(np.float64)
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    out, ece = [], 0.0
    for b in range(bins):
        m = which == b
        if m.any():
            out.append((float(p[m].mean()), float(y[m].mean()), int(m.sum())))
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece), out
