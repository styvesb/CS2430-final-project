"""SPICE draft predictor on Qwen3-30B-A3B (reimplementation, not the authors' code).

Method (from SPICE's released draft_model.py, adapted to a real model):
  from the target's true hidden state entering anchor layer a, for l = a, a+1, ...:
    z      = h + Attn_l(RMSNorm(h))                 frozen target attention
    logits = Router_l(RMSNorm(z)) + C(context)      frozen target router + history term
    top-k experts, gates renormalised as the target does
    h'     = z + sum_k gate_k * U_{l,e_k} D_l RMSNorm(z)   LoRE: rank-r surrogate per expert,
                                                          shared down-projection per layer
    context = GRU(probs, context)                   routing history
  losses: KL(target route || predicted route) + lambda * alignment MSE on hidden states
  (route-KL + 0.1 * align by default, as in SPICE). Confidence at a layer is the
  predicted top-k probability mass, averaged over the pass's 3 tokens.

Our adaptations, all documented in README.md:
- Attention is the target's real attention over the true context KV cache
  (prefix of the pass) plus the pass's own predicted keys/values; SPICE's toy
  target has per-token "attention", so its code has no KV cache.
- Alignment loss is relative MSE (MSE / mean square of the target state) by
  default, because Qwen3's residual stream scale grows by orders of magnitude
  across layers; --align raw gives SPICE's plain MSE.
- History before the anchor uses the target's observed router probabilities
  (SPICE's default `observed_route_history=True`).
"""
from pathlib import Path
import json

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from . import qwen3
from .collect_states import from_bits


class StateStore:
    """Read-only access to a collect_states.py output directory."""

    def __init__(self, directory):
        self.directory = Path(directory)
        if not (self.directory / 'complete.json').exists():
            raise ValueError(f'{directory} is not a completed collection')
        plan = json.loads((self.directory / 'plan.json').read_text())
        self.config = qwen3.Qwen3Config(**plan['model_config'])
        layout = np.load(self.directory / 'layout.npz', allow_pickle=False)
        self.requests, self.passes, self.rows = layout['requests'], layout['passes'], layout['rows']
        self.plan = plan
        L = self.config.num_hidden_layers
        self._states = [np.load(self.directory / 'states' / f'layer_{l:02d}.npy', mmap_mode='r') for l in range(L + 1)]
        self._router = [np.load(self.directory / 'router' / f'layer_{l:02d}.npy', mmap_mode='r') for l in range(L)]
        self._kv = [np.load(self.directory / 'kv' / f'layer_{l:02d}.npy', mmap_mode='r') for l in range(L)]

    def request_passes(self, request):
        first, count = self.requests[request, 5], self.requests[request, 6]
        return np.arange(first, first + count)

    def states(self, layer, idx):
        return from_bits(self._states[layer][idx]).float()

    def router_logits(self, layer, idx):
        return torch.from_numpy(np.asarray(self._router[layer][idx]))

    def context_kv(self, layer, request, length):
        start = self.requests[request, 3]
        if length > self.requests[request, 4]:
            raise ValueError('Context longer than collected')
        kv = from_bits(self._kv[layer][start:start + length])          # (T, 2, Hkv, D)
        return kv[:, 0].transpose(0, 1), kv[:, 1].transpose(0, 1)      # (Hkv, T, D) each


class Batch:
    """Passes of one request, everything needed to roll out from `anchor` for `steps` layers."""

    def __init__(self, store, request, idx, anchor, steps, device, dtype):
        idx = np.sort(np.asarray(idx))
        cfg = store.config
        positions = torch.from_numpy(store.passes[idx, 3])
        self.anchor, self.steps, self.idx = anchor, steps, idx
        self.positions = (positions[:, None] + torch.arange(3)).to(device)
        length = int(positions.max())
        self.context_mask = (torch.arange(length)[None] < positions[:, None]).to(device)
        self.kv = [tuple(t.to(device, dtype) for t in store.context_kv(l, request, length))
                   for l in range(anchor, anchor + steps)]
        self.h0 = store.states(anchor, idx).to(device)
        self.history = [F.softmax(store.router_logits(l, idx).to(device), -1) for l in range(anchor)]
        self.target_probs = [F.softmax(store.router_logits(l, idx).to(device), -1)
                             for l in range(anchor, anchor + steps)]
        self.target_states = [store.states(l + 1, idx).to(device) for l in range(anchor, anchor + steps)]


class SPICEDraft(nn.Module):
    def __init__(self, config, frozen, rank=16, context_dim=64):
        super().__init__()
        self.config, self.frozen = config, frozen      # list of qwen3.AttentionWeights (not parameters)
        L, H, E = config.num_hidden_layers, config.hidden_size, config.num_experts
        self.down = nn.ModuleList(nn.Linear(H, rank, bias=False) for _ in range(L))
        for layer in self.down:
            nn.init.normal_(layer.weight, std=0.02)
        self.up = nn.ParameterList(nn.Parameter(torch.zeros(E, rank, H)) for _ in range(L))
        self.gru = nn.GRUCell(E, context_dim)
        self.context_to_logits = nn.Linear(context_dim, E, bias=False)
        self.rank, self.context_dim = rank, context_dim

    @classmethod
    def from_model_dir(cls, model_dir, device, dtype, **kwargs):
        config = qwen3.Qwen3Config.load(model_dir)
        weights = qwen3.Weights(model_dir)
        frozen = [qwen3.load_attention(weights, l, device, dtype) for l in range(config.num_hidden_layers)]
        return cls(config, frozen, **kwargs).to(device)

    def observed_context(self, history, shape):
        context = torch.zeros(*shape, self.context_dim, device=self.up[0].device)
        for probs in history:
            context = self.gru(probs.reshape(-1, probs.shape[-1]), context.reshape(-1, self.context_dim)).view(context.shape)
        return context

    def rollout(self, batch):
        """-> per rolled layer: predicted probs (B,3,E), confidence (B,3), hidden state after the layer (B,3,H)."""
        cfg = self.config
        h = batch.h0
        context = self.observed_context(batch.history, h.shape[:2])
        out = []
        causal = torch.ones(3, 3, dtype=torch.bool, device=h.device).tril()
        mask = torch.cat([batch.context_mask[:, None, :].expand(-1, 3, -1),
                          causal.expand(len(h), 3, 3)], dim=-1)
        for step in range(batch.steps):
            layer = batch.anchor + step
            w = self.frozen[layer]
            dtype = w.q.dtype
            x = qwen3.rms_norm(h.to(dtype), w.input_norm, cfg.rms_norm_eps)
            q, k, v = qwen3.project_qkv(x, w, batch.positions, cfg)
            ctx_k, ctx_v = batch.kv[step]
            keys = torch.cat([ctx_k.expand(len(h), -1, -1, -1), k], dim=-2)
            values = torch.cat([ctx_v.expand(len(h), -1, -1, -1), v], dim=-2)
            z = h + qwen3.attend(q, keys, values, mask, w, cfg).float()
            xn = qwen3.rms_norm(z.to(dtype), w.post_norm, cfg.rms_norm_eps)
            logits = F.linear(xn, w.router).float() + self.context_to_logits(context)
            probs = F.softmax(logits, dim=-1)
            top, index = torch.topk(probs, cfg.num_experts_per_tok, dim=-1)
            confidence = top.sum(-1)
            gate = top / top.sum(-1, keepdim=True) if cfg.norm_topk_prob else top
            low = self.down[layer](xn.float())                                     # (B,3,r)
            delta = torch.einsum('btr,btkrh->btkh', low, self.up[layer][index])     # (B,3,k,H)
            h = z + (gate.unsqueeze(-1) * delta).sum(-2)
            out.append((probs, confidence, h))
            context = self.gru(probs.reshape(-1, probs.shape[-1]),
                               context.reshape(-1, self.context_dim)).view(context.shape)
        return out


def losses(out, batch, align_lambda=0.1, align='relative'):
    route = torch.stack([F.kl_div(p.clamp_min(1e-8).log().flatten(0, 1), t.flatten(0, 1), reduction='batchmean')
                         for (p, _, _), t in zip(out, batch.target_probs)]).mean()
    if align == 'relative':
        terms = [F.mse_loss(h, t) / t.pow(2).mean().clamp_min(1e-6) for (_, _, h), t in zip(out, batch.target_states)]
    elif align == 'raw':
        terms = [F.mse_loss(h, t) for (_, _, h), t in zip(out, batch.target_states)]
    else:
        raise ValueError(align)
    align_loss = torch.stack(terms).mean()
    return route + align_lambda * align_loss, route.detach(), align_loss.detach()


def pass_scores(probs):
    """(B,3,E) per-token probabilities -> (B,E) pass score (expected routed occurrences)."""
    return probs.sum(1)


def recall_at(scores, needed, k=8):
    """Mean over passes of |top-k(scores) ∩ needed| / |needed|; needed is a (B,E) 0/1 tensor."""
    top = torch.topk(scores, k, dim=-1).indices
    hit = needed.gather(-1, top).sum(-1)
    return (hit / needed.sum(-1).clamp_min(1)).mean().item()


def save(model, path, extra):
    trainable = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(dict(state=trainable, rank=model.rank, context_dim=model.context_dim, **extra), path)


def load(path, model_dir, device, dtype):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = SPICEDraft.from_model_dir(model_dir, device, dtype, rank=checkpoint['rank'],
                                      context_dim=checkpoint['context_dim'])
    model.load_state_dict(checkpoint['state'])
    return model.eval(), checkpoint
