"""Actual vLLM Qwen block construction/loading/postprocessing; no inference."""
import argparse
import gc
import copy
import json
import os
from pathlib import Path
import tempfile

import torch
from safetensors import safe_open
from vllm.engine.arg_utils import EngineArgs
from vllm.config import set_current_vllm_config
from vllm.distributed import init_distributed_environment, ensure_model_parallel_initialized, destroy_model_parallel, destroy_distributed_environment
from vllm.model_executor.models.qwen3_moe import Qwen3MoeSparseMoeBlock
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from vllm.model_executor.layers.fused_moe.cpu_backed import expert_views, CPUBackedMoEMethod, validate_config
from .vllm_storage import create_expert_store
from .cache import ExpertCache


def checkpoint_weights(root):
    index = json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
    prefix = 'model.layers.0.mlp.'
    for name, shard in index.items():
        if name.startswith(prefix):
            with safe_open(root/shard, framework='pt', device='cpu') as f:
                yield name.removeprefix(prefix), f.get_tensor(name)


@torch.inference_mode()
def run(root, output):
    output.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_device(0)
    with tempfile.TemporaryDirectory() as rendezvous:
        init_distributed_environment(world_size=1, rank=0,
            distributed_init_method='file://'+rendezvous+'/init', local_rank=0)
        reports = []
        for enabled in (False, True):
            os.environ['VLLM_CPU_BACKED_EXPERTS'] = str(int(enabled))
            config = EngineArgs(model=str(root), dtype='bfloat16', enforce_eager=True,
                                max_num_seqs=1, max_model_len=128,
                                kernel_config={'moe_backend':'triton'}).create_engine_config()
            if enabled:
                for section, field, value in [
                    ('device_config', 'device_type', 'cpu'),
                    ('model_config', 'dtype', torch.float16),
                    ('model_config', 'enforce_eager', False),
                    ('scheduler_config', 'max_num_seqs', 2),
                    ('parallel_config', 'tensor_parallel_size', 2),
                    ('kernel_config', 'moe_backend', 'flashinfer_cutlass')]:
                    invalid = copy.deepcopy(config)
                    setattr(getattr(invalid, section), field, value)
                    try:
                        validate_config(invalid, None, 'model.layers.0.mlp.experts')
                    except ValueError:
                        pass
                    else:
                        raise AssertionError(f'Unsupported configuration accepted: {field}')
            gc.collect()
            torch.cuda.empty_cache()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            with set_current_vllm_config(config), torch.device('cuda'), _dtype():
                ensure_model_parallel_initialized(1, 1)
                block = Qwen3MoeSparseMoeBlock(config, prefix='model.layers.0.mlp')
                AutoWeightsLoader(block).load_weights(checkpoint_weights(root))
                process_weights_after_loading(block, config.model_config, torch.device('cuda'))
            torch.cuda.synchronize()
            owned = {n: {'device':str(p.device),'bytes':p.numel()*p.element_size()}
                     for n,p in block.named_parameters()}
            expert_parameters = [p for n,p in block.named_parameters() if 'w13_weight' in n or 'w2_weight' in n]
            assert len(expert_parameters) == 2
            assert block.gate.weight.is_cuda
            source_gate = next(t for n,t in checkpoint_weights(root) if n == 'gate.weight')
            assert torch.equal(block.gate.weight.cpu(), source_gate)
            record = {'enabled': enabled, 'parameters':owned,
                      'load_peak_bytes':torch.cuda.max_memory_allocated()-baseline,
                      'load_retained_bytes':torch.cuda.memory_allocated()-baseline}
            if enabled:
                assert all(p.device.type == 'cpu' and p.is_pinned() for p in expert_parameters)
                views = expert_views(block)
                assert len(views) == 128
                for name, original in checkpoint_weights(root):
                    if not name.startswith('experts.'):
                        continue
                    _, expert, projection, _ = name.split('.')
                    w13,w2 = views[0,int(expert)]
                    actual = {'gate_proj':w13[:768], 'up_proj':w13[768:], 'down_proj':w2}[projection]
                    assert torch.equal(actual, original), name
                # No full layer may even be temporarily materialized by postprocessing.
                assert record['load_peak_bytes'] < 64*1024**2
                before_store = torch.cuda.memory_allocated()
                store = create_expert_store(block, 8*9437184)
                assert torch.cuda.memory_allocated()-before_store == store.allocated_bytes
                for key, source in views.items():
                    assert all(a.data_ptr()==b.data_ptr() for a,b in zip(source,store.weights[key]))
                cache = ExpertCache(store)
                for e in range(16):
                    key = (0,e)
                    slot = cache.admit(key, next(iter(cache.resident)) if len(cache.resident)==8 else None)
                    assert all(torch.equal(b[slot].cpu(), s) for b,s in zip(store.buffers,views[key]))
                assert cache.evictions == 8
                record.update(cache_bytes=store.allocated_bytes, transferred_experts=16,
                              evictions=cache.evictions, cpu_views_share_storage=True)
                for module in block.modules():
                    if isinstance(getattr(module,'quant_method',None),CPUBackedMoEMethod):
                        try:
                            module.quant_method.apply()
                        except RuntimeError:
                            pass
                        else:
                            raise AssertionError('Experimental execution must reject')
                del cache,store,views,source,actual,w13,w2
            else:
                assert all(p.is_cuda for p in expert_parameters)
                assert not any(isinstance(getattr(m,'quant_method',None),CPUBackedMoEMethod) for m in block.modules())
            reports.append(record)
            print(json.dumps(record), flush=True)
            del block, expert_parameters
        (output/'results.json').write_text(json.dumps(reports,indent=2)+'\n')
        destroy_model_parallel()
        destroy_distributed_environment()


from contextlib import contextmanager
@contextmanager
def _dtype():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=Path('models/qwen3-target'))
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    run(args.checkpoint,args.output_dir)
