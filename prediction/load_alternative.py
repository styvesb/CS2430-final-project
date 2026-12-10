"""Load a study checkpoint for prediction without any target-model dependency."""
import json
from pathlib import Path

import torch
from torch import nn

from prediction.alternatives import RouterProbe
from prediction.run_alternatives import restore, model_input


class DraftPredictor(nn.Module):
    """Raw draft taps -> routing logits, with checkpoint-matched normalization.

    Token heads accept [B,J,2048] (J=1 or 2); union heads need [B,2,2048].
    Outputs are [B,J,48,128] or [B,48,128]. These scores never replace the
    native router and must not change speculative acceptance.
    """
    def __init__(self, result_path, device='cpu', fold_router=True):
        super().__init__()
        result = json.loads(Path(result_path).read_text())
        config = result['config']
        if config['kind'] == 'baseline':
            raise ValueError('Use the existing Ridge loader for legacy baseline artifacts')
        self.kind, self.task = config['kind'], config['task']
        self.model = restore(result, device)
        if fold_router and isinstance(self.model, RouterProbe):
            self.model = self.model.folded()
        checkpoint = torch.load(result['checkpoint'], weights_only=True, map_location=device)
        self.register_buffer('mean', checkpoint['mean'].float())
        self.register_buffer('scale', checkpoint['scale'].float())
        self.eval()

    def _apply(self, fn, recurse=True):
        # Keep normalization identical to training even when readout weights are
        # converted to BF16; preserve original values across the conversion.
        originals = {name: self._buffers[name] for name in ('mean', 'scale') if name in self._buffers}
        super()._apply(fn, recurse=recurse)
        for name, value in originals.items():
            self._buffers[name] = value.to(device=self._buffers[name].device, dtype=torch.float32)
        return self

    def forward(self, raw):
        if raw.ndim != 3 or raw.shape[-1] != 2048 or raw.shape[1] not in (1, 2):
            raise ValueError('Expected [B,J,2048], J=1 or 2')
        if self.task == 'union' and raw.shape[1] != 2:
            raise ValueError('Union predictor requires both candidate states')
        x = (raw.float()-self.mean)/self.scale
        # Inference dtype follows model buffers/parameters after .to(dtype=...).
        reference = next(iter(self.model.parameters()), None)
        if reference is None:
            reference = next(self.model.buffers())
        return self.model(model_input(x.to(reference.dtype), self.kind))
