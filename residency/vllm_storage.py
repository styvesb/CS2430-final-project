"""One shared GPU slot pool over the modified vLLM model's pinned CPU owners."""
from .cache import TorchExpertStore


def create_expert_store(model, budget_bytes):
    if hasattr(model, '_residency_expert_store'):
        raise RuntimeError('An expert store already exists for this model')
    from vllm.model_executor.layers.fused_moe.cpu_backed import expert_views
    store = TorchExpertStore(expert_views(model), budget_bytes, device='cuda')
    model._residency_expert_store = store
    return store


class CachedExecution:
    """One demand-only scheduler/cache shared by all layers of one loaded model."""
    def __init__(self, model, budget_bytes):
        from .cache import ExpertCache
        from .scheduler import ResidencyScheduler
        self.store = create_expert_store(model, budget_bytes)
        layers = sorted({layer for layer, _ in self.store.weights})
        if layers != list(range(len(layers))):
            raise ValueError('Execution requires contiguous layers starting at zero')
        if self.store.capacity < 8:
            raise ValueError('Cache must hold at least eight experts')
        self.cache = ExpertCache(self.store)
        self.scheduler = ResidencyScheduler(self.cache, layers=len(layers), predicted_per_layer=0)
        self.executed_layers = set()

    def apply(self, layer_id, x, weights, ids):
        from .execution import execute_routed, vllm_unquantized_kernel
        scheduler = self.scheduler
        if layer_id == 0:
            if scheduler.active:
                raise RuntimeError('Previous model forward did not finish; reset explicitly')
            scheduler.begin_pass(None)
        try:
            output = execute_routed(scheduler, layer_id, x, weights, ids, vllm_unquantized_kernel)
            self.executed_layers.add(layer_id)
            if layer_id == scheduler.layers-1:
                scheduler.end_pass()
            return output
        except Exception:
            scheduler.abort_pass()
            raise


def bind_cached_execution(model, budget_bytes):
    from vllm.model_executor.layers.fused_moe.cpu_backed import CPUBackedMoEMethod
    methods = [m.quant_method for m in model.modules()
               if isinstance(getattr(m, 'quant_method', None), CPUBackedMoEMethod)]
    if not methods:
        return
    if hasattr(model, '_residency_execution'):
        raise RuntimeError('Execution is already bound; weight reload is unsupported')
    if budget_bytes < 8*9437184:
        raise ValueError('GPU expert budget must hold eight complete BF16 experts')
    execution = CachedExecution(model, budget_bytes)
    model._residency_execution = execution
    for method in methods:
        method.cached_execution = execution
