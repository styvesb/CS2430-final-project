"""Minimal Qwen3-MoE layer math, loaded layer by layer from safetensors.

Used twice, so both uses share one tested implementation:
- collect_states.py runs the exact target (attention + routed experts) layer by
  layer over many requests, holding one layer's weights at a time (~1.3 GB for
  Qwen3-30B-A3B), so it needs neither the full 61 GB model in memory nor vLLM.
- model.py (SPICE) reuses the frozen attention, norms and routers.

Numerics follow Hugging Face transformers' Qwen3MoE (RMSNorm in float32 then
cast, router softmax in float32, top-k renormalisation, SiLU-gated experts);
tests/test_spice_phase1.py checks equality against it on a tiny random model.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Qwen3Config:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    norm_topk_prob: bool
    vocab_size: int

    @classmethod
    def load(cls, model_dir):
        raw = json.loads((Path(model_dir) / 'config.json').read_text())
        rope = raw.get('rope_parameters') or {}
        scaling = raw.get('rope_scaling') or {}
        rope_type = rope.get('rope_type', scaling.get('rope_type', scaling.get('type', 'default')))
        if rope_type not in (None, 'default'):
            raise ValueError(f'Unsupported RoPE scaling: {rope_type}')
        if raw.get('mlp_only_layers') or raw.get('decoder_sparse_step', 1) != 1:
            raise ValueError('Expected every layer to be MoE')
        heads = raw['num_attention_heads']
        return cls(hidden_size=raw['hidden_size'], num_hidden_layers=raw['num_hidden_layers'],
                   num_attention_heads=heads, num_key_value_heads=raw['num_key_value_heads'],
                   head_dim=raw.get('head_dim') or raw['hidden_size'] // heads,
                   rms_norm_eps=raw['rms_norm_eps'],
                   rope_theta=float(rope.get('rope_theta', raw.get('rope_theta', 10000.0))),
                   num_experts=raw.get('num_experts', raw.get('num_local_experts')),
                   num_experts_per_tok=raw['num_experts_per_tok'],
                   moe_intermediate_size=raw['moe_intermediate_size'],
                   norm_topk_prob=bool(raw.get('norm_topk_prob', False)), vocab_size=raw['vocab_size'])


class Weights:
    """Lazy tensor access by name across sharded safetensors files."""

    def __init__(self, model_dir):
        from safetensors import safe_open
        self.model_dir = Path(model_dir)
        index = self.model_dir / 'model.safetensors.index.json'
        if index.exists():
            mapping = json.loads(index.read_text())['weight_map']
        else:
            files = sorted(self.model_dir.glob('*.safetensors'))
            if not files:
                raise FileNotFoundError(f'No safetensors in {model_dir}')
            mapping = {}
            for path in files:
                with safe_open(path, 'pt') as f:
                    mapping.update({k: path.name for k in f.keys()})
        self.mapping = mapping
        self._open = {}
        self._safe_open = safe_open

    def has(self, name):
        return name in self.mapping

    def get(self, name, device='cpu', dtype=None):
        file = self.mapping[name]
        if file not in self._open:
            self._open[file] = self._safe_open(self.model_dir / file, 'pt')
        tensor = self._open[file].get_tensor(name)
        return tensor.to(device=device, dtype=dtype or tensor.dtype)


@dataclass
class AttentionWeights:
    input_norm: torch.Tensor
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    o: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    post_norm: torch.Tensor
    router: torch.Tensor


def load_attention(weights, layer, device, dtype):
    p = f'model.layers.{layer}.'
    get = lambda name: weights.get(p + name, device, dtype)
    return AttentionWeights(get('input_layernorm.weight'), get('self_attn.q_proj.weight'),
                            get('self_attn.k_proj.weight'), get('self_attn.v_proj.weight'),
                            get('self_attn.o_proj.weight'), get('self_attn.q_norm.weight'),
                            get('self_attn.k_norm.weight'), get('post_attention_layernorm.weight'),
                            get('mlp.gate.weight'))


def load_experts(weights, layer, config, device, dtype):
    """(gate (E, I, H), up (E, I, H), down (E, H, I)) from per-expert or fused keys."""
    p = f'model.layers.{layer}.mlp.experts.'
    if weights.has(p + 'gate_up_proj'):
        gate_up = weights.get(p + 'gate_up_proj', device, dtype)
        gate, up = gate_up.chunk(2, dim=1)
        return gate.contiguous(), up.contiguous(), weights.get(p + 'down_proj', device, dtype)
    stack = lambda name: torch.stack([weights.get(f'{p}{e}.{name}.weight', device, dtype)
                                      for e in range(config.num_experts)])
    return stack('gate_proj'), stack('up_proj'), stack('down_proj')


def rms_norm(x, weight, eps):
    dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return weight * xf.to(dtype)


def rope(positions, config, dtype):
    """cos, sin of shape (L, head_dim) for integer positions (L,)."""
    dim = config.head_dim
    inv = 1.0 / (config.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.int64,
                                                     device=positions.device).float() / dim))
    freqs = positions.float()[:, None] * inv[None]
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def project_qkv(x_normed, w, positions, config):
    """x_normed (..., L, H) -> q (..., Hq, L, D), k and v (..., Hkv, L, D); RoPE applied to q, k."""
    *lead, length, _ = x_normed.shape
    d = config.head_dim
    q = F.linear(x_normed, w.q).view(*lead, length, config.num_attention_heads, d)
    k = F.linear(x_normed, w.k).view(*lead, length, config.num_key_value_heads, d)
    v = F.linear(x_normed, w.v).view(*lead, length, config.num_key_value_heads, d)
    q = rms_norm(q, w.q_norm, config.rms_norm_eps).transpose(-3, -2)
    k = rms_norm(k, w.k_norm, config.rms_norm_eps).transpose(-3, -2)
    v = v.transpose(-3, -2)
    cos, sin = rope(positions.reshape(-1), config, q.dtype)
    cos, sin = cos.view(*positions.shape, d).unsqueeze(-3), sin.view(*positions.shape, d).unsqueeze(-3)
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin, v


def attend(q, k, v, mask, w, config):
    """q (..., Hq, Lq, D), k/v (..., Hkv, Lk, D), mask bool (..., Lq, Lk) True = attend -> (..., Lq, H)."""
    groups = config.num_attention_heads // config.num_key_value_heads
    k = k.repeat_interleave(groups, dim=-3)
    v = v.repeat_interleave(groups, dim=-3)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.unsqueeze(-3))
    out = out.transpose(-3, -2).reshape(*q.shape[:-3], q.shape[-2], -1)
    return F.linear(out, w.o)


def route(x_normed, router, config):
    """-> logits (in x dtype), top-k weights, top-k indices; as HF Qwen3MoeTopKRouter."""
    logits = F.linear(x_normed, router)
    probs = F.softmax(logits, dtype=torch.float, dim=-1)
    top, index = torch.topk(probs, config.num_experts_per_tok, dim=-1)
    if config.norm_topk_prob:
        top = top / top.sum(dim=-1, keepdim=True)
    return logits, top.to(logits.dtype), index


def experts_forward(x, weights_top, index, experts):
    """Exact routed experts for x (N, H); as HF Qwen3MoeExperts."""
    gate, up, down = experts
    out = torch.zeros_like(x)
    for expert in torch.unique(index).tolist():
        token, slot = torch.where(index == expert)
        h = x[token]
        h = F.silu(F.linear(h, gate[expert])) * F.linear(h, up[expert])
        h = F.linear(h, down[expert]) * weights_top[token, slot, None]
        out.index_add_(0, token, h.to(out.dtype))
    return out


def decoder_layer(h, positions, mask, attention, experts, config):
    """One exact layer over a single packed sequence h (L, H).

    Returns (new h, post-RoPE k and v (Hkv, L, D), router logits (L, E), top-k indices (L, k)).
    """
    x = rms_norm(h, attention.input_norm, config.rms_norm_eps)
    q, k, v = project_qkv(x, attention, positions, config)
    z = h + attend(q, k, v, mask, attention, config)
    x = rms_norm(z, attention.post_norm, config.rms_norm_eps)
    logits, top, index = route(x, attention.router, config)
    return z + experts_forward(x, top, index, experts), k, v, logits, index
