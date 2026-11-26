"""Bridge for the existing fitted draft-only StandardScaler and Ridge."""
import numpy as np


class DraftRidgePredictor:
    def __init__(self, scaler, ridge):
        if (getattr(scaler, 'n_features_in_', None) != 4096
                or getattr(ridge, 'coef_', np.empty(0)).shape != (6144, 4096)
                or getattr(ridge, 'intercept_', np.empty(0)).shape != (6144,)):
            raise ValueError("Requires fitted draft-only scaler and 6144-output Ridge")
        self.scaler, self.ridge = scaler, ridge

    def predict(self, draft_features):
        features = np.asarray(draft_features)
        if features.shape != (2, 2048) or not np.isfinite(features).all():
            raise ValueError("Expected two ordered EAGLE-3 hidden vectors (2, 2048)")
        # Match build_dataset_v2 then train_linear, including dataset rounding.
        with np.errstate(over='ignore'):
            x = features.astype(np.float16).astype(np.float32).reshape(1, 4096)
        if not np.isfinite(x).all():
            raise ValueError("Features overflow dataset float16 representation")
        scores = self.ridge.predict(self.scaler.transform(x)).reshape(48, 128)
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite Ridge scores")
        return scores


class PredictionMailbox:
    """Single-request handoff: explicit identity prevents using stale proposals.

    The runtime supplies the SAME immutable identity at proposal completion and
    verification start, including request ID and monotonically unique proposal
    ID. A mismatch consumes/discards the prediction and uses demand-only fallback.
    """
    def __init__(self, predictor):
        self.predictor = predictor
        self.pending = None

    def publish(self, proposal_identity, draft_features):
        if self.pending is not None:
            raise RuntimeError("Unconsumed proposal; discard it before publishing another")
        self.pending = (proposal_identity, self.predictor.predict(draft_features))

    def take(self, proposal_identity):
        pending, self.pending = self.pending, None
        return pending[1] if pending is not None and pending[0] == proposal_identity else None

    def discard(self):
        self.pending = None


class DraftResidencyController:
    """Load once, predict at proposal completion, consume at target-pass start."""
    def __init__(self, scheduler, predictor):
        self.scheduler = scheduler
        self.mailbox = PredictionMailbox(predictor)

    @classmethod
    def from_artifact(cls, scheduler, path):
        from .artifact import RidgeArtifact
        return cls(scheduler, RidgeArtifact(path))

    def proposal_complete(self, identity, draft_features):
        if self.scheduler.active:
            raise RuntimeError('Finish the target pass before publishing its next proposal')
        self.mailbox.publish(identity, draft_features)

    def begin_verification(self, identity):
        if self.scheduler.active:
            raise RuntimeError('Target pass already active')
        self.scheduler.begin_pass(self.mailbox.take(identity))

    def end_verification(self):
        self.scheduler.end_pass()

    def reset(self):
        self.mailbox.discard()
        self.scheduler.abort_pass()
