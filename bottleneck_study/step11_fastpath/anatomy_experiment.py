"""Where does a request's host time go? Real model, one startup per cache configuration.

For each mode and prompt (cold cache before every request, same engine settings as the capacity runs):
  plain    ordinary request (reference latency and token IDs)
  timers   same request with wall-clock accumulators wrapped around the model-runner step, the
           per-layer residency path and its sub-steps (inclusive times; see NESTING)
  cprofile (first prompt only) same request under cProfile in the engine thread
The wrappers are installed and removed at request boundaries inside the worker process; no source
file is modified and no caching decision changes (token IDs must equal the plain request's).
"""
import argparse, cProfile, io, json, os, pstats, sys, time, traceback
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

import capacity_experiment as ce
from capacity_experiment import CapacityWorker

NESTING = """step = execute_model + sample_tokens (+ take_draft_token_ids); gaps = engine time between steps
execute_model > routed (one call per MoE layer) > x.route_sync, s.prepare_layer, s.ensure_experts, x.remap,
  kernel, x.clone, s.release_experts, s.finish_layer
s.ensure_experts > s._victim, s._admit > c._admit_async > b.make_reusable, b.evict, b.load > copy_call
s.ensure_experts > c.acquire_group > b.demand, b.acquire     s.release_experts > c.release_group > b.release, b.poll
s.prepare_layer / s.finish_layer / s.begin_pass > s._advance > s._victim, s._admit (speculative)
cuda:<name> are the backend's individual CUDA API calls (inside the b.* entries above)"""

T = defaultdict(int); N = defaultdict(int); SPANS = defaultdict(list); ORIGINALS = []


def timed(name, fn, span=False):
    def wrapper(*a, **k):
        s = perf_counter_ns()
        try:
            return fn(*a, **k)
        finally:
            e = perf_counter_ns(); T[name] += e - s; N[name] += 1
            if span: SPANS[name].append((s, e))
    return wrapper


def patch(obj, attr, name, span=False):
    if not hasattr(obj, attr): return
    had = attr in getattr(obj, '__dict__', {})
    original = getattr(obj, attr)
    ORIGINALS.append((obj, attr, had, obj.__dict__.get(attr) if had else None))
    setattr(obj, attr, timed(name, original, span))


def routed_instrumented(scheduler, layer_id, hidden_states, topk_weights, topk_ids, kernel):
    """residency.execution.execute_routed (prototype version) with phase timers; same logic."""
    import torch
    t0 = perf_counter_ns()
    rows = topk_ids.detach().cpu().tolist()
    t1 = perf_counter_ns(); T['x.route_sync'] += t1 - t0; N['x.route_sync'] += 1
    if any(not 0 <= e < scheduler.experts for row in rows for e in row):
        raise ValueError("Router returned an invalid expert ID")
    group_capacity = getattr(scheduler.cache, 'group_capacity', scheduler.cache.capacity)
    if any(len(set(row)) > group_capacity for row in rows):
        raise ValueError("Cache must fit a complete token's routed experts")
    trace = getattr(scheduler, 'oracle_trace', None)
    if trace is not None:
        trace.layer(layer_id, rows)
    scheduler.prepare_layer(layer_id)
    outputs = []
    try:
        start = 0
        while start < len(rows):
            end, needed = start, set()
            while end < len(rows) and len(needed | set(rows[end])) <= group_capacity:
                needed.update(rows[end]); end += 1
            mapping = scheduler.ensure_experts(layer_id, sorted(needed))
            N['x.groups'] += 1; N['x.uses'] += len(needed); N['x.rows'] += end - start
            t2 = perf_counter_ns()
            buffers, base = scheduler.cache.store.buffers, 0
            page = getattr(scheduler.cache.store, 'page_slots', 0)
            if getattr(scheduler.cache, 'pages', 1) > 1:
                base = min(mapping.values()) // page * page
                if max(mapping.values()) >= base + page:
                    raise RuntimeError('Layer experts span more than one slot page')
                buffers = tuple(buffer[base:base + page] for buffer in buffers)
            if os.getenv('VPR_ASYNC_REMAP', '0') == '1':
                remapped = torch.tensor([[mapping[e] - base for e in row] for row in rows[start:end]],
                                        dtype=topk_ids.dtype).pin_memory().to(topk_ids.device, non_blocking=True)
            else:
                remapped = torch.tensor([[mapping[e] - base for e in row] for row in rows[start:end]],
                                        dtype=topk_ids.dtype, device=topk_ids.device)
            t3 = perf_counter_ns(); T['x.remap'] += t3 - t2; N['x.remap'] += 1
            output = kernel(hidden_states[start:end], buffers, topk_weights[start:end], remapped)
            t4 = perf_counter_ns()
            outputs.append(output.clone())
            T['x.clone'] += perf_counter_ns() - t4; N['x.clone'] += 1
            scheduler.release_experts()
            start = end
        scheduler.finish_layer(layer_id)
    except Exception:
        scheduler.abort_pass()
        raise
    return torch.cat(outputs, dim=0) if outputs else torch.empty_like(hidden_states)


class AnatomyWorker(CapacityWorker):
    def anatomy_start(self):
        import residency.execution as rx
        assert not ORIGINALS
        T.clear(); N.clear(); SPANS.clear()
        mr = self.model_runner; e = mr.get_model()._residency_execution
        s, c = e.scheduler, e.cache; b = c.transfer_backend; lc = b.lifecycle
        for attr in ('execute_model', 'sample_tokens', 'take_draft_token_ids'): patch(mr, attr, 'step.' + attr, span=True)
        for attr in ('begin_pass', 'prepare_layer', 'ensure_experts', 'release_experts', 'finish_layer', 'end_pass', '_victim', '_advance', '_admit'):
            patch(s, attr, 's.' + attr)
        for attr in ('acquire_group', 'release_group', '_admit_async', 'touch'): patch(c, attr, 'c.' + attr)
        for attr in ('load', 'demand', 'acquire', 'release', 'poll', 'make_reusable', 'evict', '_check', 'acquire_group', 'release_group'): patch(b, attr, 'b.' + attr)
        patch(b, '_copy_tensor', 'copy_call')
        for attr in ('poll', 'reserve_ordered', 'reserve'): patch(lc, attr, 'lc.' + attr)
        original_cuda = b._cuda
        def cuda(operation, name='cuda.operation'):
            t = perf_counter_ns()
            try:
                return original_cuda(operation, name)
            finally:
                T['cuda:' + name] += perf_counter_ns() - t; N['cuda:' + name] += 1
        ORIGINALS.append((b, '_cuda', '_cuda' in b.__dict__, b.__dict__.get('_cuda'))); b._cuda = cuda
        ORIGINALS.append((rx, 'vllm_unquantized_kernel', True, rx.vllm_unquantized_kernel))
        rx.vllm_unquantized_kernel = timed('kernel', rx.vllm_unquantized_kernel)
        ORIGINALS.append((rx, 'execute_routed', True, rx.execute_routed))
        rx.execute_routed = timed('routed', routed_instrumented)
        observer = getattr(mr._proposal_tracker(), 'observer', None)
        if observer is not None:
            for attr in ('capture', 'observe', 'consume', 'predict'): patch(observer, attr, 'observer.' + attr)
        return len(ORIGINALS)

    def anatomy_report(self):
        for obj, attr, had, value in reversed(ORIGINALS):
            if had: setattr(obj, attr, value)
            else: delattr(obj, attr)
        ORIGINALS.clear()
        spans = sorted(x for v in SPANS.values() for x in v)
        total = spans[-1][1] - spans[0][0] if spans else 0
        inside = sum(e - s for s, e in spans)
        out = dict(ms={k: v / 1e6 for k, v in T.items()}, calls=dict(N), span_ms=total / 1e6, step_gaps_ms=(total - inside) / 1e6,
                   steps={k: len(v) for k, v in SPANS.items()})
        T.clear(); N.clear(); SPANS.clear()
        return out

    def profile_start(self):
        self._profile = cProfile.Profile(); self._profile.enable(); return True

    def profile_stop(self, path):
        self._profile.disable(); self._profile.dump_stats(path)
        texts = {}
        for key in ('tottime', 'cumulative'):
            buffer = io.StringIO(); pstats.Stats(self._profile, stream=buffer).strip_dirs().sort_stats(key).print_stats(45)
            texts[key] = buffer.getvalue()
        del self._profile
        return texts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--slots', type=int, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--modes', default='demand,new_mlp'); p.add_argument('--tokens', type=int, default=96)
    p.add_argument('--prompts', type=int, default=2); p.add_argument('--gpu-memory-utilization', type=float, default=0.5)
    p.add_argument('--page-slots', type=int, default=0)
    p.add_argument('--async-remap', action='store_true'); p.add_argument('--group-fastpath', action='store_true'); p.add_argument('--eviction-rule', default='lru')
    a = p.parse_args()
    modes = a.modes.split(','); out = a.out.resolve(); out.mkdir(parents=True, exist_ok=False)
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): assert os.getenv(key) == '4'
    os.environ.update(VPR_TRACE_EXECUTION='0', VLLM_CPU_BACKED_EXPERTS='1',
        VLLM_CPU_EXPERT_CACHE_BYTES=str(a.slots * ce.SLOT_BYTES), VLLM_RESIDENCY_TRANSFER_MODE='async', VLLM_RESIDENCY_ASYNC_METRICS='0',
        VLLM_RESIDENCY_PREFETCH_BUDGET='8', VLLM_RESIDENCY_PROPOSAL_IDENTITY='1', VLLM_RESIDENCY_GUIDED='0',
        VLLM_RESIDENCY_OBSERVE='0', VLLM_RESIDENCY_EVICTION_POLICY='default', VPR_EXPERT_PAGE_SLOTS=str(a.page_slots),
        VPR_ASYNC_REMAP='1' if a.async_remap else '0', VPR_GROUP_FASTPATH='1' if a.group_fastpath else '0', VPR_EVICTION_RULE=a.eviction_rule)
    if a.slots in (8, 16, 32, 64): os.environ['VLLM_CPU_EXPERT_CACHE_SLOTS'] = str(a.slots)
    else: os.environ.pop('VLLM_CPU_EXPERT_CACHE_SLOTS', None)
    for key in ('VLLM_RESIDENCY_ORACLE_RECORD', 'VLLM_RESIDENCY_ORACLE_REPLAY', 'CS2430_TRACE_DIR'): os.environ.pop(key, None)
    import subprocess, hashlib, residency
    root = Path(residency.__file__).resolve().parents[1]
    git = lambda *args: subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True).stdout
    artifacts = {m: dict(path=str(Path(ce.HEADS[m]).resolve()), sha256=ce.sha(ce.HEADS[m])) for m in modes if m in ce.HEADS}
    prompts = [dict(id=f'system_20261106_{i:02d}', prompt=text) for i, (kind, text) in enumerate(ce.PROMPTS)][:a.prompts]
    config = dict(protocol='bottleneck-anatomy-v1', async_remap=a.async_remap, group_fastpath=a.group_fastpath, eviction_rule=a.eviction_rule, slots=a.slots, page_slots=a.page_slots, modes=modes, tokens=a.tokens, prompts=[q['id'] for q in prompts],
                  gpu_memory_utilization=a.gpu_memory_utilization, source_root=str(root), source_head=git('rev-parse', 'HEAD').strip(),
                  source_diff_sha256=hashlib.sha256(git('diff', '--', 'residency').encode()).hexdigest(), script_sha256=ce.sha(__file__),
                  nesting=NESTING, argv=sys.argv)
    (out / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from residency.performance_eval import request
    try:
        llm = LLM(model='models/qwen3-target', dtype='bfloat16', enforce_eager=True, max_num_seqs=1,
                  max_model_len=512, max_num_batched_tokens=512, gpu_memory_utilization=a.gpu_memory_utilization, async_scheduling=False,
                  enable_prefix_caching=False, kernel_config={'moe_backend': 'triton'}, seed=2430,
                  speculative_config=dict(method='eagle3', model='models/eagle3-draft', num_speculative_tokens=2, enable_adaptive_verification=False),
                  worker_extension_cls='anatomy_experiment.AnatomyWorker')
        rpc = lambda name, *args: llm.llm_engine.collective_rpc(name, args=args)[0]
        params = SamplingParams(temperature=0, max_tokens=a.tokens, ignore_eos=True, seed=2430, output_kind=RequestOutputKind.CUMULATIVE)
        reference = {}

        def execute(mode, prompt, kind):
            start = rpc('set_capacity_mode', mode, str(out / 'unused'), artifacts)
            extra = {}
            if kind == 'timers': rpc('anatomy_start')
            if kind == 'cprofile': rpc('profile_start')
            response, timing = request(llm, prompt['prompt'], params)
            if kind == 'timers': extra['anatomy'] = rpc('anatomy_report')
            if kind == 'cprofile':
                texts = rpc('profile_stop', str(out / f'{mode}_{prompt["id"]}.prof'))
                for key, text in texts.items(): (out / f'{mode}_{prompt["id"]}_cprofile_{key}.txt').write_text(text)
            row = dict(mode=mode, slots=a.slots, prompt_id=prompt['id'], kind=kind, timing=timing, token_ids=list(response.outputs[0].token_ids), start=start, **extra)
            row['diagnostics'] = rpc('system_diagnostics'); ce.compact(row)
            ids = reference.setdefault(prompt['id'], row['token_ids'])
            assert row['token_ids'] == ids, 'Generation differs from the plain demand request'
            with (out / 'anatomy.jsonl').open('a') as f: f.write(json.dumps(row) + '\n')
            e = row['diagnostics']['measurement']['execution']
            print(a.slots, mode, kind, prompt['id'], round(timing['request_latency_ms'], 1), 'ms loads', e['cache_loads'], 'hits', e['cache_hits'], flush=True)

        for mode in modes: execute(mode, prompts[0], 'warmup')
        for prompt in prompts:
            for mode in modes:
                execute(mode, prompt, 'plain'); execute(mode, prompt, 'timers')
        for mode in modes: execute(mode, prompts[0], 'cprofile')
        (out / 'complete.json').write_text(json.dumps(dict(passed=True)) + '\n'); print('COMPLETE', flush=True)
    except BaseException:
        (out / 'failure.json').write_text(json.dumps(dict(traceback=traceback.format_exc())) + '\n'); raise


if __name__ == '__main__':
    main()
