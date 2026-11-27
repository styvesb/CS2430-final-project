"""O3: one-startup correctness-gated async demand/Ridge/Oracle-K8 comparison."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import traceback

from .async_benchmark import BenchmarkWorker, validate, work, plan as c4f_plan
from .performance_eval import request

MODES = ('demand', 'ridge', 'oracle')
ORDERS = [list(MODES[i % 3:] + MODES[:i % 3]) if i < 3 else
          list(reversed(MODES[(i-3) % 3:] + MODES[:(i-3) % 3])) for i in range(5)]


class OracleWorker(BenchmarkWorker):
    def set_oracle_mode(self, mode, path, preserve_cache=False):
        if mode not in (*MODES, 'record', 'belady'):
            raise ValueError(mode)
        e = self.model_runner.get_model()._residency_execution
        assert not e.scheduler.active
        e.cache.drain_transfers()
        assert e.oracle_trace is None or e.oracle_trace.active is None
        policy = 'belady' if mode == 'belady' else 'default'
        e.scheduler.eviction_policy = policy
        os.environ['VLLM_RESIDENCY_EVICTION_POLICY'] = policy
        os.environ.pop('VLLM_RESIDENCY_ORACLE_RECORD', None)
        os.environ.pop('VLLM_RESIDENCY_ORACLE_REPLAY', None)
        e.oracle_trace = e.scheduler.oracle_trace = None
        setup = self.set_residency_comparison_mode(
            'guided' if mode in ('ridge', 'oracle', 'belady') else 'demand', preserve_cache)
        from .oracle import OracleTrace
        if mode == 'record':
            os.environ['VLLM_RESIDENCY_ORACLE_RECORD'] = path
            trace = OracleTrace(path, 'record')
        elif mode in ('oracle', 'belady'):
            if not hasattr(self, '_preloaded_oracle'):
                self._preloaded_oracle = OracleTrace(path, 'replay')
            trace = self._preloaded_oracle
            if mode == 'belady' and trace.future_index is None:
                from .belady import FutureAccessIndex
                trace.future_index = FutureAccessIndex.from_records(trace.records)
            assert str(trace.path) == path
            trace.reset()
            os.environ['VLLM_RESIDENCY_ORACLE_REPLAY'] = path
        else:
            trace = None
        e.oracle_trace = e.scheduler.oracle_trace = trace
        # Apply observer enabled state now, never after a timed request begins.
        self.model_runner._proposal_tracker()
        assert e.scheduler.lookahead == 4 and e.prefetch_budget == 8
        assert e.transfer_mode == 'async' and e.cache.capacity == 64
        snapshot = self.benchmark_snapshot()
        return dict(setup=setup, snapshot=snapshot,
                    oracle=trace.diagnostics() if trace else None)


    def set_belady_audit(self, enabled):
        """Untimed correctness-only checking; removed before benchmark requests."""
        scheduler = self.model_runner.get_model()._residency_execution.scheduler
        assert not scheduler.active
        if not enabled:
            scheduler._victim = self._victim_before_audit
            result = dict(self._belady_audit)
            result['passes'] = sorted(result['passes'])
            del self._victim_before_audit
            return result
        assert not hasattr(self, '_victim_before_audit')
        original = scheduler._victim
        self._victim_before_audit = original
        counts = dict(legal_checks=0, belady_checks=0, fallback_checks=0,
                      passes=set(), min_epoch=None, max_epoch=None)
        self._belady_audit = counts
        def checked(*, mandatory):
            candidates = set(scheduler.cache.resident) - scheduler.locked
            if not mandatory:
                candidates -= scheduler.protected
            result = original(mandatory=mandatory)
            if not candidates:
                assert result is None
                return result
            assert result in candidates
            counts['legal_checks'] += 1
            trace = getattr(scheduler, 'oracle_trace', None)
            if scheduler.eviction_policy == 'belady' and trace is not None and trace.active is not None:
                index=trace.future_index
                epoch=(index.epoch_for(trace.cursor,scheduler.current,scheduler.belady_group_index)
                       if hasattr(index,'group_epochs') else trace.cursor*scheduler.layers+scheduler.current)
                assert result == trace.future_index.victim(candidates,epoch,scheduler.cache.recency)
                counts['belady_checks'] += 1
                counts['passes'].add(trace.cursor)
                counts['min_epoch'] = epoch if counts['min_epoch'] is None else min(epoch,counts['min_epoch'])
                counts['max_epoch'] = epoch if counts['max_epoch'] is None else max(epoch,counts['max_epoch'])
            else:
                assert result == min(candidates,key=lambda k:(
                    k in scheduler.protected,scheduler._value(k),scheduler.cache.recency[k],k))
                counts['fallback_checks'] += 1
            return result
        scheduler._victim = checked
        return dict(enabled=True)


def summarize(rows, modes=MODES):
    groups = {}
    for mode in modes:
        selected = [r for r in rows if r['kind'] == 'measured' and r['mode'] == mode]
        assert len(selected) == 5
        values = [r['timing']['request_latency_ms'] for r in selected]
        groups[mode] = dict(latency_ms=values, median_ms=statistics.median(values),
            mean_ms=statistics.mean(values), stdev_ms=statistics.stdev(values),
            min_ms=min(values), max_ms=max(values))
    return groups


def oracle_expectations(reference, trace_path):
    """Build the gate from the recorded supported identities, outside timing."""
    from .oracle import OracleTrace
    trace = OracleTrace(trace_path, 'replay')
    supported = len(trace.records)
    assert supported > 0, 'No supported reference identities'
    assert {row['request'] for row in trace.records} == {0}, 'Expected one reference request'
    e = reference['diagnostics']['measurement']['execution']
    recorded = e['oracle']
    start = reference['start']['oracle']
    assert not recorded['active']
    assert recorded['cursor'] == recorded['passes'] - start['passes'] == supported
    spec = reference['diagnostics']['measurement']['speculation']
    total = spec['verifications']
    forwards = e['load_lifecycle']['counts']['completed_passes']
    assert supported <= total <= forwards
    unsupported = total - supported
    prefill = forwards - total
    fallbacks = {key: count for key, count in (
        ('prefill', prefill), ('missing_or_mismatched_prediction', unsupported)) if count}
    assert recorded['rejected'] - start['rejected'] == sum(fallbacks.values())
    return dict(supported=supported, total_verifications=total, forwards=forwards,
        fallbacks=fallbacks, token_ids=reference['token_ids'], speculation=work(reference),
        trace_sha256=hashlib.sha256(Path(trace_path).read_bytes()).hexdigest())


def check_oracle(row, start, expected):
    e = row['diagnostics']['measurement']['execution']
    oracle = e['oracle']
    supported = expected['supported']
    assert row['token_ids'] == expected['token_ids'], 'Output token mismatch'
    assert work(row) == tuple(expected['speculation']), 'Speculation mismatch'
    assert oracle['remaining_records'] == 0 and not oracle['active']
    assert start['cursor'] == 0 and not start['active']
    assert start['remaining_records'] == supported
    assert oracle['cursor'] == supported, 'Missing supported oracle pass'
    assert oracle['passes'] - start['passes'] == supported, 'Missing supported oracle match'
    assert e['lifecycle']['guided_passes'] == supported, 'Supported pass used fallback'
    assert e['load_lifecycle']['counts']['completed_passes'] == expected['forwards']
    # Unsupported forwards must use the existing demand-only begin_pass(None).
    # Extra fallbacks cannot conceal a missing supported identity.
    assert e['fallback_reasons'] == expected['fallbacks'], 'Unexpected fallback'
    fallback_count = sum(expected['fallbacks'].values())
    assert e['lifecycle']['demand_fallbacks'] == fallback_count
    assert oracle['rejected'] - start['rejected'] == fallback_count
    assert e['lifecycle']['resets'] == 0, 'Replay reset or error'


def audit_saved(root):
    """Revalidate existing real-model evidence without model/GPU initialization."""
    rows = [json.loads(line) for line in (root/'requests.jsonl').read_text().splitlines()]
    assert len(rows) == 2 and [r['mode'] for r in rows] == ['record', 'oracle']
    reference, replay = rows
    expected = oracle_expectations(reference, root/'reference_trace.jsonl')
    for row in rows:
        validate(row, reference)
        assert (row['diagnostics']['measurement']['execution']['cache_pointers']
                == reference['diagnostics']['measurement']['execution']['cache_pointers'])
    check_oracle(replay, replay['start']['oracle'], expected)
    assert '[shutdown] MPClient: complete' in (root/'run.log').read_text()
    return dict(correctness_passed=True, supported_matches=expected['supported'],
        verification_events=expected['total_verifications'], expected_fallbacks=expected['fallbacks'],
        trace_sha256=expected['trace_sha256'], shutdown_complete=True,
        benchmark_run=False, note='Original harness failure preserved; saved routing matches and corrected gate passed')


def benchmark_source(root):
    """CPU-only preflight; reuse validated evidence and never open a recorder."""
    audit_saved(root)
    reference = json.loads((root/'requests.jsonl').read_text().splitlines()[0])
    path = (root/'reference_trace.jsonl').resolve()
    return reference, oracle_expectations(reference, path), str(path)


def run(root, benchmark_only=False, belady_comparison=False):
    source = Path('experiments/oracle_k8_v1') if belady_comparison else root
    saved = benchmark_source(source) if benchmark_only or belady_comparison else None
    modes = ('demand', 'oracle', 'belady') if belady_comparison else MODES
    orders = [[{'demand':'demand','ridge':'oracle','oracle':'belady'}[m] for m in order]
              for order in ORDERS] if belady_comparison else ORDERS
    if benchmark_only:
        root = root/'latency_v1'
    root.mkdir(parents=True, exist_ok=False)
    frozen = c4f_plan(Path('experiments/async_comparison_c4f_v1'))
    base = frozen['base']
    provenance = dict(project=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        vllm=subprocess.check_output(['git','-C','runtime/vllm','rev-parse','HEAD'],text=True).strip(),
        dirty=subprocess.check_output(['git','status','--porcelain'],text=True),
        harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    manifest = dict(protocol='oracle-belady-o4-v1' if belady_comparison else 'oracle-o3-v1', frozen_c4f=frozen, orders=orders,
        measured_per_mode=5, warm_cache='cold 24-token same-policy primer then drained retained cache',
        profiler=False, async_metrics=False, provenance=provenance,
        benchmark_only=benchmark_only, belady_comparison=belady_comparison, modes=modes, reference_trace=saved[2] if saved else None,
        note='Oracle lookup/ranking and layer comparisons included; recording excluded from measurements')
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        assert os.getenv(key) == '4'
    for key in ('VLLM_RESIDENCY_ORACLE_RECORD','VLLM_RESIDENCY_ORACLE_REPLAY'):
        os.environ.pop(key,None)
    os.environ.update(VLLM_CPU_BACKED_EXPERTS='1', VLLM_CPU_EXPERT_CACHE_SLOTS='64',
        VLLM_CPU_EXPERT_CACHE_BYTES=str(base['cache_bytes']), VLLM_RESIDENCY_TRANSFER_MODE='async',
        VLLM_RESIDENCY_ASYNC_METRICS='0', VLLM_RESIDENCY_PREFETCH_BUDGET='8',
        VLLM_RESIDENCY_PROPOSAL_IDENTITY='1', VLLM_RESIDENCY_GUIDED='0', VLLM_RESIDENCY_OBSERVE='0',
        VLLM_RESIDENCY_EVICTION_POLICY='default')
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    llm = None
    try:
        llm = LLM(model='models/qwen3-target', dtype='bfloat16', enforce_eager=True,
            max_num_seqs=1, max_model_len=base['max_model_len'],
            max_num_batched_tokens=base['max_num_batched_tokens'], gpu_memory_utilization=.5,
            async_scheduling=False, enable_prefix_caching=False, kernel_config={'moe_backend':'triton'},
            seed=2430, speculative_config=dict(method='eagle3',model='models/eagle3-draft',
                num_speculative_tokens=2,enable_adaptive_verification=False),
            worker_extension_cls='residency.oracle_benchmark.OracleWorker')
        pointers = None
        reference = saved[0] if saved else None
        expected = saved[1] if saved else None
        rows = []
        path = saved[2] if saved else str((root/'reference_trace.jsonl').resolve())
        def reset(mode, warm=False):
            nonlocal pointers
            state = llm.llm_engine.collective_rpc('set_oracle_mode',args=(mode,path,warm))[0]
            actual = state['setup']['pointers']
            if pointers is None: pointers = actual
            assert actual == pointers
            snap = state['snapshot']
            assert len(snap['resident_keys']) == (64 if warm else 0)
            assert snap['state']['pending'] == snap['state']['readers'] == 0
            return state
        def execute(mode, kind, repeat, start, tokens=24):
            result,timing = request(llm,base['prompts'][0]['prompt'],SamplingParams(
                temperature=0,max_tokens=tokens,seed=2430,output_kind=RequestOutputKind.CUMULATIVE))
            row = dict(mode=mode,kind=kind,repeat=repeat,transfer_mode='async',timing=timing,
                token_ids=result.outputs[0].token_ids,text=result.outputs[0].text,start=start)
            with (root/'generations.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            row['diagnostics'] = llm.llm_engine.collective_rpc('benchmark_diagnostics')[0]
            with (root/'requests.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            assert row['diagnostics']['measurement']['execution']['cache_pointers'] == pointers
            if tokens == 24:
                validate(row,reference)
                if mode in ('oracle','belady'):
                    check_oracle(row,start['oracle'],expected)
                    e = row['diagnostics']['measurement']['execution']
                    assert e['eviction_policy'] == ('belady' if mode == 'belady' else 'default')
                    if mode == 'belady':
                        assert e['scheduler']['belady_lookup_calls'] > 0
                        assert e['scheduler']['belady_fallback_calls'] > 0
                elif mode == 'ridge':
                    e = row['diagnostics']['measurement']['execution']
                    prediction = row['diagnostics']['measurement']['prediction']
                    assert e['lifecycle']['guided_passes'] == expected['supported']
                    assert e['fallback_reasons'] == expected['fallbacks']
                    assert prediction['stats']['matching_verifications'] == expected['supported']
                    assert prediction['artifact_load_count'] == 1 and not prediction['pending']
                else:
                    assert row['diagnostics']['measurement']['execution']['scheduler']['speculative_loads'] == 0
            rows.append(row)
            print(mode,kind,repeat,round(timing['request_latency_ms'],3),'ms',flush=True)
            return row
        if belady_comparison:
            start = reset('belady')
            llm.llm_engine.collective_rpc('set_belady_audit',args=(True,))
            correctness = execute('belady','correctness',-1,start)
            audit = llm.llm_engine.collective_rpc('set_belady_audit',args=(False,))[0]
            assert audit['belady_checks'] > 0 and audit['fallback_checks'] > 0
            assert audit['passes'] == list(range(expected['supported']))
            (root/'correctness.json').write_text(json.dumps(dict(passed=True,expected=expected,
                victim_audit=audit,replay=correctness['diagnostics']['measurement']['execution']['oracle']),indent=2)+'\n')
        elif benchmark_only:
            # Preload once at a drained boundary; no reference/replay request.
            reset('oracle')
        else:
            reference = execute('record','correctness_reference',-1,reset('record'))
            expected = oracle_expectations(reference,path)
            replay = execute('oracle','correctness_replay',-1,reset('oracle'))
            assert work(reference) == work(replay) and reference['token_ids'] == replay['token_ids']
            (root/'correctness.json').write_text(json.dumps(dict(passed=True,
                tokens=reference['token_ids'],speculation=work(reference),startups=1,
                expected=expected,
                recorded_passes=reference['diagnostics']['measurement']['execution']['oracle']['cursor'],
                replay=replay['diagnostics']['measurement']['execution']['oracle']),indent=2)+'\n')
        # Ridge artifact is loaded once by drained configuration; warm its projection.
        if not belady_comparison:
            execute('ridge','warmup',-1,reset('ridge'),12)
        for repeat,order in enumerate(orders):
            for mode in order:
                execute(mode,'primer',repeat,reset(mode))
                execute(mode,'measured',repeat,reset(mode,True))
        (root/'statistics.json').write_text(json.dumps(summarize(rows,modes),indent=2)+'\n')
        llm.llm_engine.engine_core.shutdown()
        llm = None
        (root/'complete.json').write_text(json.dumps(dict(passed=True,startups=1,requests=len(rows),measured=15,
            shutdown=True))+'\n')
    except BaseException:
        (root/'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        if llm is not None:
            llm.llm_engine.engine_core.shutdown()


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--audit-existing',action='store_true')
    parser.add_argument('--benchmark-only',action='store_true')
    parser.add_argument('--belady-comparison',action='store_true')
    args=parser.parse_args()
    if args.benchmark_only and args.belady_comparison:
        parser.error('Choose only one benchmark protocol')
    if args.audit_existing:
        print(json.dumps(audit_saved(args.output_dir),indent=2))
    else:
        run(args.output_dir, benchmark_only=args.benchmark_only, belady_comparison=args.belady_comparison)
