"""Resolve capacity from real CPU tensor sizes before allocating GPU slots."""

def cache_allocation(weights, budget_bytes=None, slots=None):
    sample=next(iter(weights.values()))
    slot_bytes=sum(t.numel()*t.element_size() for t in sample)
    if slot_bytes<=0:raise ValueError('Empty expert weights')
    if slots is not None:
        if str(slots) not in ('8','16','32','64'):
            raise ValueError('VLLM_CPU_EXPERT_CACHE_SLOTS must be 8, 16, 32 or 64')
        capacity=int(slots)
    elif budget_bytes is None:
        capacity=8
    else:
        capacity=int(budget_bytes)//slot_bytes
    if capacity<8 or capacity>len(weights):
        raise ValueError('Expert cache capacity must fit top-8 and available expert owners')
    allocated=capacity*slot_bytes
    if budget_bytes is not None and allocated>budget_bytes:
        raise ValueError('Slot capacity exceeds explicit cache byte budget')
    return capacity,allocated,slot_bytes


def checkpoint_slot_bytes(root):
    """Read actual BF16 expert projection shapes without loading tensor data."""
    import json
    import math
    from pathlib import Path
    from safetensors import safe_open
    root=Path(root)
    index=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
    total=0
    for projection in ('gate_proj','up_proj','down_proj'):
        name=f'model.layers.0.mlp.experts.0.{projection}.weight'
        with safe_open(root/index[name],framework='pt',device='cpu') as checkpoint:
            tensor=checkpoint.get_slice(name)
            if tensor.get_dtype()!='BF16':raise ValueError('Capacity protocol requires BF16 experts')
            total+=math.prod(tensor.get_shape())*2
    return total
