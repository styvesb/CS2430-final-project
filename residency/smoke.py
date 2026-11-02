"""Deterministic CPU-only, multi-pass correctness demonstration.

python -m residency.smoke
Synthetic scores and weights here are fixtures, not fitted Ridge predictions.
"""
import numpy as np
import torch
import torch.nn.functional as F
from . import ExpertCache, TorchExpertStore, ResidencyScheduler, execute_routed


def reference_kernel(x, buffers, weights, ids):
    w13, w2 = buffers
    result = torch.zeros_like(x)
    for token in range(len(x)):
        for rank in range(ids.shape[1]):
            expert = ids[token, rank]
            gate, up = F.linear(x[token], w13[expert]).chunk(2)
            result[token] += F.linear(F.silu(gate) * up, w2[expert]) * weights[token, rank]
    return result


def run():
    generator = torch.Generator().manual_seed(2430)
    weights = {(l, e): (torch.randn(6, 4, generator=generator),
                        torch.randn(4, 3, generator=generator))
               for l in range(3) for e in range(5)}
    store = TorchExpertStore(weights, 2 * 36 * 4, device='cpu')
    cache = ExpertCache(store)
    scheduler = ResidencyScheduler(cache, layers=3, experts=5, predicted_per_layer=1)
    rng = np.random.default_rng(2430)
    for pass_id in range(3):
        scheduler.begin_pass(rng.normal(size=(3, 5)) if pass_id != 1 else None)
        for layer in range(3):
            x = torch.randn(3, 4, generator=generator)
            ids = torch.tensor([[0, 1], [2, 3], [4, 0]])
            routing_weights = torch.softmax(torch.randn(3, 2, generator=generator), dim=-1)
            full = tuple(torch.stack([weights[layer, e][j] for e in range(5)]) for j in range(2))
            expected = reference_kernel(x, full, routing_weights, ids)
            actual = execute_routed(scheduler, layer, x, routing_weights, ids, reference_kernel)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        scheduler.end_pass()
    assert store.allocated_bytes <= 288
    print(f'3 passes: outputs identical; {cache.loads} loads, {cache.evictions} evictions; '
          f'{store.allocated_bytes} bytes / 288 byte budget (CPU fixture).')


if __name__ == '__main__':
    run()
