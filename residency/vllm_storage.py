"""One shared GPU slot pool over the modified vLLM model's pinned CPU owners."""
from .cache import TorchExpertStore


def create_expert_store(model, budget_bytes):
    if hasattr(model, '_residency_expert_store'):
        raise RuntimeError('An expert store already exists for this model')
    from vllm.model_executor.layers.fused_moe.cpu_backed import expert_views
    store = TorchExpertStore(expert_views(model), budget_bytes, device='cuda')
    model._residency_expert_store = store
    return store
