"""Compare actual Qwen MoE forwards, including its gate/router, using real weights."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import torch
from vllm.engine.arg_utils import EngineArgs
from vllm.config import set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.distributed import (init_distributed_environment, ensure_model_parallel_initialized,
                             destroy_model_parallel, destroy_distributed_environment)
from vllm.model_executor.models.qwen3_moe import Qwen3MoeSparseMoeBlock
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.model_executor.model_loader.utils import process_weights_after_loading
from .loading_correctness import checkpoint_weights, _dtype
from .gpu_correctness import difference


@torch.inference_mode()
def run(root, output):
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(2430)
    torch.cuda.set_device(0)
    from vllm.v1.worker.workspace import init_workspace_manager
    init_workspace_manager(torch.device("cuda:0"))
    expected, routing, inputs, results = [], [], [], []
    with tempfile.TemporaryDirectory() as temporary:
        init_distributed_environment(world_size=1, rank=0, local_rank=0,
                                    distributed_init_method='file://'+temporary+'/init')
        for experimental in (False, True):
            os.environ['VLLM_CPU_BACKED_EXPERTS'] = str(int(experimental))
            config = EngineArgs(model=str(root),dtype='bfloat16',enforce_eager=True,
                max_num_seqs=1,max_model_len=128,kernel_config={'moe_backend':'triton'}).create_engine_config()
            with set_current_vllm_config(config), torch.device('cuda'), _dtype():
                ensure_model_parallel_initialized(1,1)
                block = Qwen3MoeSparseMoeBlock(config,prefix='model.layers.0.mlp')
                AutoWeightsLoader(block).load_weights(checkpoint_weights(root))
                process_weights_after_loading(block,config.model_config,torch.device('cuda'))
            if not experimental:
                candidates = torch.randn(64,2048,device='cuda',dtype=torch.bfloat16)
                with set_current_vllm_config(config):
                    logits = block.gate(candidates)[0]
                    _, ids = block.experts.router.select_experts(candidates,logits)
                rows = ids.cpu().tolist()
                overlap = next(j for j in range(1,64) if 0 < len(set(rows[0])&set(rows[j])) < 8)
                disjoint = next(j for j in range(1,64) if not set(rows[0])&set(rows[j]))
                inputs = [candidates[[0]],candidates[[0]],candidates[[0,overlap]],
                          candidates[[0,disjoint]],candidates[[disjoint]],candidates[[0]]]
            captures = []
            original = block.experts.router.select_experts
            def capture(*args,**kwargs):
                weights,ids = original(*args,**kwargs)
                captures.append((weights.clone(),ids.clone()))
                return weights,ids
            block.experts.router.select_experts = capture
            for index,x in enumerate(inputs):
                with set_current_vllm_config(config), set_forward_context(None,config):
                    actual = block(x)
                weights,ids = captures[-1]
                if not experimental:
                    expected.append(actual.clone())
                    routing.append((weights,ids))
                else:
                    assert torch.equal(weights,routing[index][0]) and torch.equal(ids,routing[index][1])
                    torch.testing.assert_close(actual,expected[index],rtol=.016,atol=.002)
                    cache = block._residency_execution.cache
                    metrics = dict(case=index,union=len(set(ids.flatten().tolist())),
                                   hits=cache.hits,misses=cache.misses,evictions=cache.evictions,
                                   **difference(actual,expected[index]))
                    results.append(metrics)
                    print(json.dumps(metrics),flush=True)
            if experimental:
                store=block._residency_expert_store
                assert store.allocated_bytes == 75497472
                assert all(p.device.type=='cpu' for n,p in block.named_parameters() if 'w13_weight' in n or 'w2_weight' in n)
                assert block._residency_execution.cache.hits > 0
                assert block._residency_execution.cache.evictions > 0
            else:
                assert not hasattr(block,'_residency_execution')
            del block
        destroy_model_parallel()
        destroy_distributed_environment()
    (output/'results.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=Path('models/qwen3-target'))
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    try:
        run(args.checkpoint,args.output_dir)
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()
