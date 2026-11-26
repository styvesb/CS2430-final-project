"""Verify-Pass Residency prototype; imports never initialize a runtime.

Lazy exports keep artifact inference NumPy-only even without PyTorch installed.
"""
from importlib import import_module

_EXPORTS = {
    'ExpertCache': 'cache', 'TorchExpertStore': 'cache',
    'ResidencyScheduler': 'scheduler', 'DraftRidgePredictor': 'predictor',
    'PredictionMailbox': 'predictor', 'DraftResidencyController': 'predictor',
    'RidgeArtifact': 'artifact', 'execute_routed': 'execution',
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(f'.{_EXPORTS[name]}', __name__), name)
    globals()[name] = value
    return value
