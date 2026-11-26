"""Isolated real-weight GPU correctness test; never constructs the target model."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from . import TorchExpertStore, ExpertCache, ResidencyScheduler, execute_routed
from .execution import vllm_unquantized_kernel


def load_experts(checkpoint, count=16):
    """Canonical Triton SiLU layout: cat([gate, up], dim=0), unchanged down.

    Preserve checkpoint IDs 0..count-1 at original layer 0. No transposition,
    quantization, backend shuffling, or model construction.
    """
    checkpoint = Path(checkpoint)
    config = json.loads((checkpoint / 'config.json').read_text())
    if (config['model_type'] != 'qwen3_moe' or config['hidden_act'] != 'silu'
            or config.get('quantization_config') or not 8 <= count <= config['num_experts']):
        raise ValueError('Requires unquantized SiLU Qwen3 MoE and at least eight experts')
    index = json.loads((checkpoint / 'model.safetensors.index.json').read_text())['weight_map']
    weights, provenance = {}, {}
    for expert in range(count):
        tensors = {}
        for projection in ('gate', 'up', 'down'):
            name = f'model.layers.0.mlp.experts.{expert}.{projection}_proj.weight'
            shard = checkpoint / index[name]
            with safe_open(shard, framework='pt', device='cpu') as source:
                tensors[projection] = source.get_tensor(name)
            provenance[name] = {'shard': shard.name, 'sha256': hashlib.sha256(
                tensors[projection].view(torch.uint8).numpy().tobytes()).hexdigest()}
        h, intermediate = config['hidden_size'], config['moe_intermediate_size']
        for projection, shape in [('gate', (intermediate, h)), ('up', (intermediate, h)),
                                  ('down', (h, intermediate))]:
            if tensors[projection].shape != shape or tensors[projection].dtype != torch.bfloat16:
                raise ValueError(f'Unexpected {projection} checkpoint shape/dtype')
        weights[0, expert] = (torch.cat([tensors['gate'], tensors['up']], dim=0).contiguous(),
                             tensors['down'].contiguous())
    return weights, provenance


def difference(actual, expected):
    a, b = actual.float(), expected.float()
    return {'max_absolute': float((a-b).abs().max()),
            'max_relative': float(((a-b).abs() / b.abs().clamp_min(1e-8)).max()),
            'exact_equal': bool(torch.equal(actual, expected))}


@torch.inference_mode()
def run(checkpoint, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU unavailable; run on GPU host/outside restricted sandbox')
    torch.manual_seed(2430)
    torch.cuda.manual_seed_all(2430)
    cpu, provenance = load_experts(checkpoint)
    slot_bytes = sum(t.numel()*t.element_size() for t in cpu[0, 0])
    store = TorchExpertStore(cpu, 8*slot_bytes, device='cuda')
    cache = ExpertCache(store)
    scheduler = ResidencyScheduler(cache, layers=1, experts=16, predicted_per_layer=8)
    # Reference remains fully resident, independently of the cache and its copies.
    reference = tuple(torch.stack([cpu[0, e][j] for e in range(16)]).cuda() for j in range(2))
    cases = [('single_miss_wrong_prediction', [list(range(8))], True),
             ('single_hit', [list(range(8))], False),
             ('overlap', [list(range(8)), list(range(2, 10)), list(range(8))], True),
             ('disjoint', [list(range(8)), list(range(8, 16))], False),
             ('consecutive_wrong_prediction', [list(range(8))], True)]
    results = []
    pointers = [t.data_ptr() for t in store.buffers]
    for name, rows, wrong in cases:
        ids = torch.tensor(rows, dtype=torch.int64, device=store.device)
        x = torch.randn(len(rows), 2048, device=store.device, dtype=torch.bfloat16)
        routing = torch.softmax(torch.randn(len(rows), 8, device=store.device), dim=-1)
        expected = vllm_unquantized_kernel(x, reference, routing, ids)
        before = {k: getattr(cache, k) for k in ('hits', 'misses', 'loads', 'evictions')}
        scores = np.concatenate([np.zeros(8), np.ones(8)])[None] if wrong else None
        scheduler.begin_pass(scores)
        offset = 0

        def checked_kernel(group, buffers, weights, remapped):
            nonlocal offset
            inverse = {slot: expert for (_, expert), slot in cache.resident.items()}
            original = [[inverse[slot] for slot in row] for row in remapped.cpu().tolist()]
            assert original == rows[offset:offset+len(group)], 'Expert ID remapping changed routing'
            assert torch.equal(weights, routing[offset:offset+len(group)])
            offset += len(group)
            return vllm_unquantized_kernel(group, buffers, weights, remapped)

        actual = execute_routed(scheduler, 0, x, routing, ids, checked_kernel)
        scheduler.end_pass()
        torch.cuda.synchronize()
        metrics = difference(actual, expected)
        metrics.update(name=name, tokens=len(rows), union=len(set(sum(rows, []))),
                       **{k: getattr(cache, k)-before[k] for k in before})
        # ~two BF16 eps relative tolerance; absolute bound handles near-zero cancellation.
        torch.testing.assert_close(actual, expected, rtol=0.016, atol=0.002)
        assert len(cache.resident) <= 8 and store.allocated_bytes == 8*slot_bytes
        assert pointers == [t.data_ptr() for t in store.buffers]
        for key, slot in cache.resident.items():
            for buffer, source in zip(store.buffers, cpu[key]):
                assert torch.equal(buffer[slot].cpu(), source), 'Slot weight corruption'
        if name == 'single_hit':
            assert metrics['hits'] == 8 and metrics['misses'] == 0 and metrics['loads'] == 0
        results.append(metrics)
        print(json.dumps(metrics), flush=True)
    assert cache.misses > 0 and cache.evictions > 0
    report = {'seed': 2430, 'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
              'dtype': 'bfloat16', 'kernel': 'vllm.fused_experts (unquantized Triton SiLU)',
              'checkpoint': str(Path(checkpoint).resolve()), 'original_layer': 0,
              'original_expert_ids': list(range(16)), 'slots': 8, 'slot_bytes': slot_bytes,
              'allocated_expert_bytes': store.allocated_bytes, 'rtol': 0.016, 'atol': 0.002,
              'relative_denominator_floor': 1e-8, 'weights': provenance, 'cases': results,
              'isolated_test_only': True}
    (output_dir/'results.json').write_text(json.dumps(report, indent=2)+'\n')
    print('All real-weight GPU correctness checks passed.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('models/qwen3-target'))
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    run(args.checkpoint, args.output_dir)


if __name__ == '__main__':
    main()
