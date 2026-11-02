"""NumPy-only exported Ridge inference. No sklearn/training/runtime dependency."""
from pathlib import Path
import json
import numpy as np


class RidgeArtifact:
    def __init__(self, path):
        self.path = Path(path)
        with np.load(self.path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data['metadata_json']))
            self.coef = data['coef'].copy()
            self.intercept = data['intercept'].copy()
            self.mean = data['mean'].copy()
            self.scale = data['scale'].copy()
            self.var = data['var'].copy()
        if (self.metadata.get('schema_version') != 1
                or self.metadata.get('feature_order') != 'draft_step,hidden_dimension'
                or self.metadata.get('output_order') != 'layer,expert'
                or self.metadata.get('preprocessing') != 'float16,float32,standard_scaler'
                or self.coef.shape != (6144, 4096) or self.intercept.shape != (6144,)
                or any(a.shape != (4096,) for a in (self.mean, self.scale, self.var))
                or any(not np.isfinite(a).all() for a in
                       (self.coef, self.intercept, self.mean, self.scale, self.var))
                or (self.scale <= 0).any() or (self.var < 0).any()
                or self.coef.dtype != np.float32 or self.intercept.dtype != np.float32):
            raise ValueError('Invalid draft Ridge artifact')

    def predict(self, draft_features):
        features = np.asarray(draft_features)
        if features.shape != (2, 2048) or not np.isfinite(features).all():
            raise ValueError('Expected finite (2,2048) draft features')
        with np.errstate(over='ignore'):
            x = features.astype(np.float16).astype(np.float32).reshape(1, 4096)
        if not np.isfinite(x).all():
            raise ValueError('Features overflow float16')
        # sklearn StandardScaler transforms float32 inputs in place, including
        # rounding after each operation. Do not fuse normalization into weights.
        x -= self.mean
        x /= self.scale
        scores = (x @ self.coef.T + self.intercept).reshape(48, 128)
        if not np.isfinite(scores).all():
            raise ValueError('Non-finite prediction')
        return scores
