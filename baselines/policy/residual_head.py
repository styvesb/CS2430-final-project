"""Scores from the frozen whole-pass residual MLP (`union_residual_rankloss`), CPU only.

Input is both draft states of a pass (n, 2, 2048); each is normalised with the checkpoint's train-split mean/scale, flattened to
4096 and read out as (n, 48, 128) raw logits (ranking-loss trained: not probabilities, so calibrate before use).
"""
from pathlib import Path
import numpy as np
import torch
from prediction.alternatives import make_model

CHECKPOINT = Path('experiments/alternative_predictors_20261128_v1/union_residual_rankloss/best.pt')


def load(path=CHECKPOINT):
    saved = torch.load(path, weights_only=True, map_location='cpu')
    model = make_model('union_residual')
    model.load_state_dict(saved['state'])
    return model.eval(), saved['mean'].float(), saved['scale'].float()


@torch.inference_mode()
def residual_scores(x, path=CHECKPOINT, batch=512):
    """x: (n, 2, 2048) draft states -> (n, 48, 128) float32 logits."""
    model, mean, scale = load(path)
    out = np.empty((len(x), 48, 128), np.float32)
    for i in range(0, len(x), batch):
        raw = torch.from_numpy(np.ascontiguousarray(x[i:i + batch], dtype=np.float32))
        out[i:i + batch] = model(((raw - mean) / scale).flatten(1)).numpy()
    if not np.isfinite(out).all():
        raise ValueError('Nonfinite residual-head scores')
    return out
