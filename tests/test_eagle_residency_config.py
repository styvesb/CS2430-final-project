"""CPU-only support-matrix checks using the real guard function body."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
import torch

source=Path(__file__).resolve().parents[1]/'runtime/vllm/vllm/model_executor/layers/fused_moe/cpu_backed.py'
tree=ast.parse(source.read_text())
function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate_speculation')
namespace={'torch':torch}
exec(compile(ast.Module(body=[function],type_ignores=[]),str(source),'exec'),namespace)
validate=namespace['validate_speculation']


def config():
    hf=NS(model_type='llama',hidden_size=2048,num_hidden_layers=1)
    return NS(method='eagle3',num_speculative_tokens=2,enable_adaptive_verification=False,
              num_speculative_tokens_per_batch_size=None,rejection_sample_method='standard',
              draft_model_config=NS(quantization=None,dtype=torch.bfloat16,
                  architectures=['LlamaForCausalLMEagle3'],hf_config=NS(model=hf)))


class EagleConfigTests(unittest.TestCase):
    def test_supported_and_disabled(self):
        validate(None)
        validate(config())
        with self.assertRaises(ValueError):validate(config(), async_scheduling=True)

    def test_reject_changes_to_fixed_baseline(self):
        for name,value in [('method','mtp'),('num_speculative_tokens',1),
                           ('enable_adaptive_verification',True),
                           ('num_speculative_tokens_per_batch_size',[(1,1,2)]),
                           ('rejection_sample_method','synthetic')]:
            spec=config();setattr(spec,name,value)
            with self.assertRaises(ValueError):validate(spec)
        spec=config();spec.draft_model_config.architectures=['Qwen3MoeForCausalLM']
        with self.assertRaises(ValueError):validate(spec)
        spec=config();spec.draft_model_config.dtype=torch.float16
        with self.assertRaises(ValueError):validate(spec)
