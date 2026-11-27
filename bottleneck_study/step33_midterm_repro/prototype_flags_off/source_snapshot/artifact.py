"""NumPy-only exported Ridge inference. No sklearn/training/runtime dependency."""
from pathlib import Path
import json
import hashlib
import numpy as np


class RidgeArtifact:
    def __init__(self, path, *, expected_sha256=None):
        self.path = Path(path)
        if expected_sha256 is not None and hashlib.sha256(self.path.read_bytes()).hexdigest() != expected_sha256:
            raise ValueError('Ridge artifact SHA-256 mismatch')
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

    def preprocess(self, draft_features):
        features = np.asarray(draft_features)
        if features.shape != (2, 2048) or not np.isfinite(features).all():
            raise ValueError('Expected finite (2,2048) draft features')
        with np.errstate(over='ignore'):
            x = features.astype(np.float16).astype(np.float32).reshape(1, 4096)
        if not np.isfinite(x).all():
            raise ValueError('Features overflow float16')
        # sklearn 1.9 StandardScaler casts its parameters to the input dtype
        # before each in-place operation. Preserve both rounding boundaries.
        x -= self.mean.astype(np.float32)
        x /= self.scale.astype(np.float32)
        return x

    def project(self, x):
        if x.shape != (1,4096) or x.dtype != np.float32:
            raise ValueError('Expected preprocessed float32 (1,4096) input')
        scores = (x @ self.coef.T + self.intercept).reshape(48, 128)
        if not np.isfinite(scores).all():
            raise ValueError('Non-finite prediction')
        return scores

    def predict(self, draft_features):
        return self.project(self.preprocess(draft_features))


class MLPArtifact(RidgeArtifact):
    """Saved 4096→256 ReLU→6144 head; identical dataset/scaler rounding.

    Reuses only preprocessing, never Ridge initialization or projection. Logits
    are ranked directly, as during training; no calibration/threshold is added.
    """
    def __init__(self, path, *, expected_sha256=None):
        self.path = Path(path)
        if expected_sha256 is not None and hashlib.sha256(self.path.read_bytes()).hexdigest() != expected_sha256:
            raise ValueError('MLP artifact SHA-256 mismatch')
        with np.load(self.path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data['configuration_json']))
            for key in ('w1','b1','w2','b2','mean','scale','var'):
                setattr(self,key,data[key].copy())
        if (self.metadata.get('hidden') != 256 or self.metadata.get('activation') != 'ReLU'
                or any(getattr(self,k).shape != shape for k,shape in
                       [('w1',(256,4096)),('b1',(256,)),('w2',(6144,256)),('b2',(6144,))])
                or any(getattr(self,k).dtype != np.float32 for k in ('w1','b1','w2','b2'))
                or any(a.shape != (4096,) for a in (self.mean,self.scale,self.var))
                or any(not np.isfinite(getattr(self,k)).all() for k in
                       ('w1','b1','w2','b2','mean','scale','var'))
                or (self.scale <= 0).any() or (self.var < 0).any()):
            raise ValueError('Invalid draft MLP artifact')

    def project(self, x):
        if x.shape != (1,4096) or x.dtype != np.float32:
            raise ValueError('Expected preprocessed float32 (1,4096) input')
        scores = (np.maximum(x @ self.w1.T + self.b1,0) @ self.w2.T + self.b2).reshape(48,128)
        if not np.isfinite(scores).all():
            raise ValueError('Non-finite prediction')
        return scores
