"""Observation-only prediction: deliberately owns no scheduler/cache/controller."""
from . import execution_trace as xt
from copy import deepcopy
from time import perf_counter_ns
import numpy as np
from .artifact import RidgeArtifact
from .predictor import PredictionMailbox

ARTIFACT_SHA256 = '3460810461d1735699587dd99794a2c5b16abbae7550c4beaf3a04bce955d2c4'


def ordered_features(steps):
    if len(steps) != 2:
        raise ValueError('Requires exactly two ordered draft steps')
    features = np.stack(steps)
    if features.shape != (2,2048) or not np.isfinite(features).all():
        raise ValueError('Expected finite draft features (2,2048)')
    return features


class RidgeObserver:
    def __init__(self, predictor):
        self.predictor = predictor
        self.artifact_load_count = 0
        self.artifact_sha256 = None
        self.mailbox = PredictionMailbox(self)
        self.stats = dict(captured_proposals=0, predictions=0, matching_verifications=0,
                          feature_copy_ns=0, preprocessing_ns=0, projection_ns=0, capture_enqueue_ns=0)
        self.rejected = {}
        self.samples = []

    @classmethod
    def from_artifact(cls, path, expected_sha256=ARTIFACT_SHA256):
        predictor = RidgeArtifact(path, expected_sha256=expected_sha256)
        observer=cls(predictor)
        observer.artifact_load_count += 1
        observer.artifact_sha256 = expected_sha256
        return observer

    def predict(self, features):
        start=perf_counter_ns()
        if xt.active(): xt.emit('ridge.preprocess.start', __name__, payload={'shape':list(features.shape), 'dtype':str(features.dtype)})
        x=self.predictor.preprocess(features)
        middle=perf_counter_ns()
        if xt.active(): xt.emit('ridge.preprocess.end', __name__, payload={'duration_ns':middle-start})
        if xt.active(): xt.emit('ridge.project.start', __name__)
        scores=self.predictor.project(x)
        end=perf_counter_ns()
        if xt.active(): xt.emit('ridge.project.end', __name__, payload={'duration_ns':end-middle})
        self.stats['preprocessing_ns'] += middle-start
        self.stats['projection_ns'] += end-middle
        self._last_times=(middle-start,end-middle)
        return scores

    def discard(self, reason, request_id=None):
        pending=self.mailbox.pending
        if pending is not None and (request_id is None or pending[0]['request_id']==request_id):
            if xt.active(): xt.emit('prediction.discard', __name__, proposal_id=xt.proposal_key(pending[0]), payload={'reason':reason})
            self.mailbox.discard()
            self.rejected[reason]=self.rejected.get(reason,0)+1

    def retain(self, identities):
        if self.mailbox.pending is not None and self.mailbox.pending[0] not in identities:
            self.discard('stale_or_unsupported')

    def publish(self, identity, features, copy_ns=0, capture_enqueue_ns=0):
        self.discard('superseded')
        if identity is None:
            return
        if xt.active():
            xt._sink.context['proposal_id']=xt.proposal_key(identity)
            xt.emit('ridge.input.available', __name__, proposal_id=xt.proposal_key(identity), payload={'shape':[2,2048], 'copy_ns':copy_ns, 'capture_enqueue_ns':capture_enqueue_ns, 'boundary':'CPU NumPy features after existing readback'})
        try:
            features=ordered_features(features)
            self.stats['captured_proposals'] += 1
            self.mailbox.publish(deepcopy(identity),features)
            scores=self.mailbox.pending[1]
            if scores.shape != (48,128) or scores.dtype != np.float32 or not np.isfinite(scores).all():
                raise ValueError('Invalid prediction scores')
        except ValueError:
            self.mailbox.discard()
            self.rejected['invalid_features']=self.rejected.get('invalid_features',0)+1
            return
        if xt.active(): xt.emit('prediction.publish', __name__, proposal_id=xt.proposal_key(identity), payload={'rankings':xt.rankings(scores), 'identity':identity})
        self.stats['predictions'] += 1
        self.stats['feature_copy_ns'] += copy_ns
        self.stats['capture_enqueue_ns'] += capture_enqueue_ns
        if len(self.samples)<128:
            self.samples.append(dict(identity=deepcopy(identity),feature_shape=list(features.shape),
                feature_dtype=str(features.dtype),score_shape=list(scores.shape),score_dtype=str(scores.dtype),copy_ns=copy_ns,
                preprocessing_ns=self._last_times[0],projection_ns=self._last_times[1]))

    def consume(self, identity):
        scores=self.mailbox.take(identity)
        if xt.active(): xt.emit('prediction.consume' if scores is not None else 'prediction.missing', __name__, proposal_id=xt.proposal_key(identity))
        if scores is None:
            self.rejected['missing_or_mismatched']=self.rejected.get('missing_or_mismatched',0)+1
            return None
        self.stats['matching_verifications'] += 1
        return scores

    def diagnostics(self):
        return dict(stats=dict(self.stats),rejected=dict(self.rejected),samples=list(self.samples),
                    pending=self.mailbox.pending is not None,artifact_load_count=self.artifact_load_count,
                    artifact_sha256=self.artifact_sha256)
