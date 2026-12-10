"""Offline routing predictors. No vLLM imports or changes to native routing."""
import torch
from torch import nn
from torch.nn import functional as F


class RankProbe(nn.Module):
    def __init__(self, width=2048, rank=96):
        super().__init__()
        self.encoder = nn.Linear(width, rank, bias=False)
        self.head = nn.Linear(rank, 6144)

    def forward(self, x):
        return self.head(self.encoder(x)).unflatten(-1, (48, 128))


class ResidualProbe(nn.Module):
    def __init__(self, width=2048, residual=True):
        super().__init__()
        self.encoder = nn.Linear(width, 384, bias=False)
        self.norm = nn.LayerNorm(384, elementwise_affine=False)
        self.block = nn.Sequential(nn.Linear(384, 256, bias=False), nn.SiLU(),
                                   nn.Linear(256, 384, bias=False)) if residual else None
        self.head = nn.Linear(384, 6144)

    def forward(self, x):
        z = self.encoder(x)
        z = z + self.block(self.norm(z)) if self.block is not None else F.silu(z)
        return self.head(z).unflatten(-1, (48, 128))


class RouterProbe(nn.Module):
    def __init__(self, coefficients, free=False):
        super().__init__()
        self.encoder = nn.Linear(2048, 128, bias=False)
        rank = coefficients.shape[-1]
        self.decode = nn.Parameter(torch.empty(48, 128, rank))
        nn.init.normal_(self.decode, std=(128 * rank)**-.5)
        if free:
            self.coefficients = nn.Parameter(coefficients.clone())
        else:
            self.register_buffer('coefficients', coefficients.clone())
        self.bias = nn.Parameter(torch.zeros(48, 128))

    def forward(self, x):
        z = self.encoder(x)
        c = torch.einsum('...h,lhr->...lr', z, self.decode)
        return torch.einsum('...lr,ler->...le', c, self.coefficients) + self.bias

    def folded(self):
        """Equivalent stacked two-GEMM path, suitable for deployment benchmarking."""
        result = RankProbe(rank=128).to(self.encoder.weight)
        with torch.no_grad():
            result.encoder.weight.copy_(self.encoder.weight)
            result.head.weight.copy_(torch.einsum('ler,lhr->leh', self.coefficients,
                                                  self.decode).flatten(0, 1))
            result.head.bias.copy_(self.bias.flatten())
        return result


class GroupedProbe(nn.Module):
    def __init__(self, groups=12, bottleneck=64):
        super().__init__()
        self.groups = groups
        self.encoder = nn.Linear(2048, 256, bias=False)
        self.adapters = nn.Parameter(torch.empty(groups, 256, bottleneck))
        self.heads = nn.Parameter(torch.empty(groups, bottleneck, 6144 // groups))
        nn.init.normal_(self.adapters, std=256**-.5)
        nn.init.normal_(self.heads, std=bottleneck**-.5)
        self.bias = nn.Parameter(torch.zeros(48, 128))

    def forward(self, x):
        z = F.silu(torch.einsum('...h,ghr->...gr', self.encoder(x), self.adapters))
        return torch.einsum('...gr,gre->...ge', z, self.heads).reshape(*x.shape[:-1], 48, 128) + self.bias


class UnionProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(2048, 256, bias=False)
        self.mix1 = nn.Linear(256, 256, bias=False)
        self.mix2 = nn.Linear(256, 256, bias=False)
        self.head = nn.Linear(256, 6144)

    def forward(self, x):
        z = self.encoder(x)
        return self.head(F.silu(self.mix1(z[:, 0]) + self.mix2(z[:, 1]))).unflatten(-1, (48, 128))


class AttentionProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(2048, 128, bias=False)
        self.queries = nn.Parameter(torch.randn(2, 48, 128) * .02)
        layer = nn.TransformerEncoderLayer(128, 4, 256, dropout=0., activation=F.silu,
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.heads = nn.Parameter(torch.randn(48, 128, 128) * 128**-.5)
        self.bias = nn.Parameter(torch.zeros(48, 128))

    def forward(self, x):
        j = x.shape[1]
        z = self.encoder(x)[:, :, None] + self.queries[None, :j]
        z = self.blocks(z.flatten(1, 2)).unflatten(1, (j, 48))
        return torch.einsum('bjlh,lhe->bjle', z, self.heads) + self.bias


def routing_labels(ids):
    if ids.dtype != torch.long:
        ids = ids.long()
    return torch.zeros(*ids.shape[:-1], 128, device=ids.device).scatter_(-1, ids, 1.)


def routing_loss(scores, labels, ranking=True):
    """Means over BCE elements and over all positive/hard-negative pairs.

    Works for both eight-positive token labels and variable-cardinality unions.
    Hard-negative mining is detached; labels never enter the inference path.
    """
    bce = F.binary_cross_entropy_with_logits(scores, labels)
    if not ranking:
        return bce
    negatives = scores.detach().masked_fill(labels.bool(), -torch.inf).topk(16, dim=-1).indices
    ns = scores.gather(-1, negatives)
    # Fixed maximum 24 positives is enough for this three-row pass contract.
    # Gathering avoids materializing 128x16 comparisons for every row.
    positive_ids = labels.topk(24, dim=-1).indices
    ps = scores.gather(-1, positive_ids)
    mask = labels.gather(-1, positive_ids)
    pair = F.softplus(ns.unsqueeze(-2) - ps.unsqueeze(-1))
    rank = (pair * mask.unsqueeze(-1)).sum() / (labels.sum() * 16).clamp_min(1)
    return .7 * bce + .3 * rank


def make_model(kind, coefficients=None):
    if kind.startswith('p1_r'):
        return RankProbe(rank=int(kind.split('_r')[1]))
    if kind == 'linear':
        return nn.Sequential(nn.Linear(2048, 6144), nn.Unflatten(-1, (48, 128)))
    if kind == 'p2':
        return ResidualProbe()
    if kind == 'shallow384':
        return ResidualProbe(residual=False)
    if kind in ('p3', 'p3_free'):
        return RouterProbe(coefficients, free=kind == 'p3_free')
    if kind.startswith('p4_'):
        groups, bottleneck = map(int, kind.split('_')[1:])
        return GroupedProbe(groups, bottleneck)
    if kind == 'p6':
        return AttentionProbe()
    if kind == 'p10':
        return UnionProbe()
    if kind == 'union_rank':
        return RankProbe(width=4096)
    if kind == 'union_residual':
        return ResidualProbe(width=4096)
    raise ValueError(kind)
