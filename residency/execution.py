"""Post-routing eager execution boundary; no routing or acceptance decisions."""
from . import execution_trace as xt
import os
import torch
from contextlib import nullcontext

# Opt-in: send each group's slot-ID tensor from pinned memory without blocking the host.
# The copy is still ordered on the compute stream before the kernel that reads it.
ASYNC_REMAP = os.getenv('VPR_ASYNC_REMAP', '0') == '1'


def execute_routed(scheduler, layer_id, hidden_states, topk_weights, topk_ids, kernel):
    """kernel(x, slot_tensors, original_weights, remapped_ids) -> output.

    CPU IDs synchronize routing before scheduling. Groups retain token order and
    each token's complete top-k list; never split/reorder its expert reduction.
    At least top-k distinct experts must fit. Kernel must not mutate slot weights.
    """
    if (hidden_states.ndim != 2 or topk_ids.ndim != 2
            or topk_weights.shape != topk_ids.shape
            or hidden_states.shape[0] != topk_ids.shape[0]
            or topk_ids.dtype not in (torch.int32, torch.int64)
            or hidden_states.device != scheduler.cache.store.device
            or topk_ids.device != hidden_states.device
            or topk_weights.device != hidden_states.device):
        raise ValueError("Invalid routed tensor shapes, devices, or ID dtype")
    rows = topk_ids.detach().cpu().tolist()
    audit = getattr(scheduler, 'route_audit', None)
    if audit is not None:
        audit.routes(layer_id, rows)
    if any(not 0 <= e < scheduler.experts for row in rows for e in row):
        raise ValueError("Router returned an invalid expert ID")
    group_capacity = getattr(scheduler.cache, 'group_capacity', scheduler.cache.capacity)
    if any(len(set(row)) > group_capacity for row in rows):
        raise ValueError("Cache must fit a complete token's routed experts")
    trace = getattr(scheduler, 'oracle_trace', None)
    if trace is not None:
        trace.layer(layer_id, rows)
    full_trace = getattr(scheduler, 'full_trace', None)       # opt-in whole-request trace for Belady (residency/future_belady.py)
    if full_trace is not None:
        full_trace.layer(layer_id, rows)
    if xt.active():
        xt.routing(layer_id, rows, topk_weights)
        xt.cache_snapshot(scheduler.cache, 'routed_layer_entry', locked=sorted(scheduler.locked), protected=sorted(scheduler.protected))
    scheduler.prepare_layer(layer_id)
    outputs = []
    try:
        start = 0
        while start < len(rows):
            end, needed = start, set()
            while end < len(rows) and len(needed | set(rows[end])) <= group_capacity:
                needed.update(rows[end])
                end += 1
            mapping = scheduler.ensure_experts(layer_id, sorted(needed))
            buffers, base = scheduler.cache.store.buffers, 0
            page = getattr(scheduler.cache.store, 'page_slots', 0)
            if getattr(scheduler.cache, 'pages', 1) > 1:
                # Paged pool: this layer's experts all sit in one page, so hand the
                # kernel a zero-copy view of that page and page-relative slot IDs.
                base = min(mapping.values()) // page * page
                if max(mapping.values()) >= base + page:
                    raise RuntimeError('Layer experts span more than one slot page')
                buffers = tuple(buffer[base:base + page] for buffer in buffers)
            if ASYNC_REMAP and topk_ids.device.type == 'cuda':
                remapped = torch.tensor([[mapping[e] - base for e in row] for row in rows[start:end]],
                                        dtype=topk_ids.dtype).pin_memory().to(topk_ids.device, non_blocking=True)
            else:
                remapped = torch.tensor([[mapping[e] - base for e in row] for row in rows[start:end]],
                                        dtype=topk_ids.dtype, device=topk_ids.device)
            backend = scheduler.cache.transfer_backend
            context = torch.profiler.record_function(f'vpr.MoE.layer{layer_id}') if (
                backend is not None and getattr(backend,'profile_ranges',False)) else nullcontext()
            with context, xt.scope('expert.execute', __name__, gpu=True, layer_id=layer_id):
                if xt.active():
                    xt.emit('expert.group', __name__, layer_id=layer_id, payload={'start_row':start, 'end_row':end, 'mapping':mapping})
                output = kernel(hidden_states[start:end], buffers,
                                topk_weights[start:end], remapped)
            # Copy in case callback returned a view into reusable scratch memory.
            outputs.append(output.clone())
            scheduler.release_experts()
            start = end
        scheduler.finish_layer(layer_id)
        if full_trace is not None:
            full_trace.finish_call()
    except Exception:
        scheduler.abort_pass()
        raise
    return torch.cat(outputs, dim=0) if outputs else torch.empty_like(hidden_states)


def vllm_unquantized_kernel(hidden_states, buffers, topk_weights, slot_ids):
    """Optional vLLM 0.32 Triton bridge, not installed into the worker.

    Only canonical unquantized SiLU gate/up [slots,2I,H], down [slots,H,I]
    weights, no biases/shared experts/EP/TP. Backend-repacked weights are NOT
    compatible. Import is lazy so CPU tests never initialize vLLM or CUDA.
    """
    if len(buffers) != 2 or hidden_states.device.type != 'cuda':
        raise ValueError("Expected two CUDA expert buffers")
    w13, w2 = buffers
    if (w13.ndim != 3 or w2.ndim != 3 or w13.shape[0] != w2.shape[0]
            or w13.shape[1] != 2 * w2.shape[2] or w13.shape[2] != w2.shape[1]
            or hidden_states.shape[1] != w13.shape[2]):
        raise ValueError("Expected canonical Qwen gate/up and down weights")
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
    return fused_experts(hidden_states, w13, w2, topk_weights, slot_ids,
                         global_num_experts=w13.shape[0])
