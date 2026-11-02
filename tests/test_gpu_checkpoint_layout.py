"""CPU-only tests of the explicit HF-to-Triton checkpoint packing."""
import json
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file
from residency.gpu_correctness import load_experts


class CheckpointLayoutTests(unittest.TestCase):
    def test_packs_gate_then_up_without_transpose_and_preserves_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = {'model_type': 'qwen3_moe', 'hidden_act': 'silu',
                      'hidden_size': 3, 'moe_intermediate_size': 2, 'num_experts': 8}
            (root/'config.json').write_text(json.dumps(config))
            tensors = {}
            for expert in range(8):
                for name, shape, value in [('gate', (2, 3), expert),
                                            ('up', (2, 3), expert+10),
                                            ('down', (3, 2), expert+20)]:
                    tensors[f'model.layers.0.mlp.experts.{expert}.{name}_proj.weight'] = (
                        torch.full(shape, value, dtype=torch.bfloat16))
            save_file(tensors, root/'fixture.safetensors')
            (root/'model.safetensors.index.json').write_text(json.dumps(
                {'weight_map': {k: 'fixture.safetensors' for k in tensors}}))
            weights, provenance = load_experts(root, count=8)
            self.assertEqual(len(weights), 8)
            self.assertEqual(len(provenance), 24)
            for expert in range(8):
                gate_up, down = weights[0, expert]
                self.assertEqual(gate_up.shape, (4, 3))
                self.assertTrue(torch.equal(gate_up[:2], tensors[f'model.layers.0.mlp.experts.{expert}.gate_proj.weight']))
                self.assertTrue(torch.equal(gate_up[2:], tensors[f'model.layers.0.mlp.experts.{expert}.up_proj.weight']))
                self.assertTrue(torch.equal(down, tensors[f'model.layers.0.mlp.experts.{expert}.down_proj.weight']))
                self.assertEqual(down.device.type, 'cpu')

    def test_rejects_quantized_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'config.json').write_text(json.dumps({'model_type': 'qwen3_moe',
                'hidden_act': 'silu', 'num_experts': 128, 'quantization_config': {'method': 'fp8'}}))
            with self.assertRaisesRegex(ValueError, 'unquantized'):
                load_experts(root)


if __name__ == '__main__':
    unittest.main()
