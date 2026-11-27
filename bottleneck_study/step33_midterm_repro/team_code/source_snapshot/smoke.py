"""Deterministic CPU-only, multi-pass correctness demonstration.

python -m residency.smoke
Synthetic scores and weights here are fixtures, not fitted Ridge predictions.
"""
import numpy as np
import argparse
import torch
import torch.nn.functional as F
from . import (ExpertCache, TorchExpertStore, ResidencyScheduler, execute_routed,
               DraftResidencyController)


def reference_kernel(x, buffers, weights, ids):
    w13, w2 = buffers
    result = torch.zeros_like(x)
    for token in range(len(x)):
        for rank in range(ids.shape[1]):
            expert = ids[token, rank]
            gate, up = F.linear(x[token], w13[expert]).chunk(2)
            result[token] += F.linear(F.silu(gate) * up, w2[expert]) * weights[token, rank]
    return result


def run(artifact=None):
    generator = torch.Generator().manual_seed(2430)
    layers, experts, topk = (48, 128, 8) if artifact else (3, 5, 2)
    weights = {(l, e): (torch.randn(6, 4, generator=generator),
                        torch.randn(4, 3, generator=generator))
               for l in range(layers) for e in range(experts)}
    budget = topk * 36 * 4
    store = TorchExpertStore(weights, budget, device='cpu')
    cache = ExpertCache(store)
    scheduler = ResidencyScheduler(cache, layers=layers, experts=experts, predicted_per_layer=1)
    controller = DraftResidencyController.from_artifact(scheduler, artifact) if artifact else None
    rng = np.random.default_rng(2430)
    for pass_id in range(3):
        if controller:
            if pass_id != 1:
                controller.proposal_complete(('fixture', pass_id), rng.normal(size=(2, 2048)))
            controller.begin_verification(('fixture', pass_id))
        else:
            scheduler.begin_pass(rng.normal(size=(layers, experts)) if pass_id != 1 else None)
        for layer in range(layers):
            x = torch.randn(3, 4, generator=generator)
            ids = torch.arange(3 * topk).reshape(3, topk) % experts
            routing_weights = torch.softmax(torch.randn(3, topk, generator=generator), dim=-1)
            full = tuple(torch.stack([weights[layer, e][j] for e in range(experts)]) for j in range(2))
            expected = reference_kernel(x, full, routing_weights, ids)
            actual = execute_routed(scheduler, layer, x, routing_weights, ids, reference_kernel)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        scheduler.end_pass()
    assert store.allocated_bytes <= budget
    print(f'3 passes: outputs identical; {cache.loads} loads, {cache.evictions} evictions; '
          f'{store.allocated_bytes} bytes / {budget} byte budget (CPU fixture).')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact', help='Optional fitted Ridge artifact; inputs/experts remain synthetic')
    run(parser.parse_args().artifact)
