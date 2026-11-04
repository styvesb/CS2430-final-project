import json
from pathlib import Path
import tempfile
import unittest
from copy import deepcopy
from unittest.mock import patch, Mock
from residency.oracle_benchmark import ORDERS, MODES, summarize, check_oracle, oracle_expectations, benchmark_source, OracleWorker
from residency.oracle import OracleTrace


def fixture():
    spec=dict(proposals=17,proposed_tokens=34,verifications=16,verified_tokens=32,accepted_tokens=7)
    start=dict(passes=20,rejected=3,cursor=0,active=False,remaining_records=15)
    row=dict(token_ids=[42],diagnostics={'measurement':{'execution':{
        'oracle':dict(remaining_records=0,active=False,cursor=15,passes=35,rejected=5),
        'lifecycle':dict(guided_passes=15,demand_fallbacks=2,resets=0),
        'fallback_reasons':{'prefill':1,'missing_or_mismatched_prediction':1},
        'load_lifecycle':{'counts':{'completed_passes':17}}},'speculation':spec}})
    expected=dict(supported=15,total_verifications=16,forwards=17,
        fallbacks={'prefill':1,'missing_or_mismatched_prediction':1},token_ids=[42],
        speculation=(17,34,16,32,7))
    return row,start,expected


class OracleBenchmarkTests(unittest.TestCase):
    def test_balanced_orders_and_all_repetitions_retained(self):
        self.assertEqual(len(ORDERS),5)
        for order in ORDERS:self.assertEqual(set(order),set(MODES))
        rows=[dict(mode=m,kind='measured',timing={'request_latency_ms':100+i})
              for m in MODES for i in range(5)]
        result=summarize(rows)
        self.assertEqual(result['oracle']['latency_ms'],[100,101,102,103,104])
        self.assertEqual(result['demand']['median_ms'],102)
        with self.assertRaises(AssertionError):summarize(rows[:-1])

    def test_benchmark_preflight_reuses_saved_reference_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);reference={'kind':'correctness_reference'}
            original=json.dumps(reference)+'\n'+json.dumps({'kind':'correctness_replay'})+'\n'
            (root/'requests.jsonl').write_text(original)
            with patch('residency.oracle_benchmark.audit_saved') as audit, patch(
                    'residency.oracle_benchmark.oracle_expectations',return_value={'supported':15}) as expect:
                actual,expected,path=benchmark_source(root)
            audit.assert_called_once_with(root)
            self.assertEqual(actual,reference)
            self.assertEqual(expected,{'supported':15})
            self.assertEqual(Path(path),root/'reference_trace.jsonl')
            self.assertEqual((root/'requests.jsonl').read_text(),original)
            with patch('residency.oracle_benchmark.audit_saved',side_effect=AssertionError('Invalid evidence')):
                with self.assertRaises(AssertionError):benchmark_source(root)

    def test_drained_policy_switch_reuses_index_and_rejects_active_pass(self):
        from types import SimpleNamespace
        from pathlib import Path
        scheduler=SimpleNamespace(active=False,lookahead=4,eviction_policy='default',oracle_trace=None)
        execution=SimpleNamespace(scheduler=scheduler,cache=SimpleNamespace(drain_transfers=Mock(),capacity=64),
            oracle_trace=None,prefetch_budget=8,transfer_mode='async')
        worker=SimpleNamespace(model_runner=SimpleNamespace(get_model=lambda:SimpleNamespace(
            _residency_execution=execution),_proposal_tracker=Mock()),
            set_residency_comparison_mode=Mock(return_value={}),benchmark_snapshot=Mock(return_value={}))
        trace=SimpleNamespace(path=Path('/trace'),active=None,future_index=None,records=[],reset=Mock(),
            diagnostics=lambda:{'cursor':0})
        with patch('residency.oracle.OracleTrace',return_value=trace) as load, patch(
                'residency.belady.FutureAccessIndex.from_records',return_value=object()), patch.dict('os.environ',{},clear=True):
            OracleWorker.set_oracle_mode(worker,'belady','/trace')
            self.assertEqual(scheduler.eviction_policy,'belady')
            self.assertIsNotNone(trace.future_index)
            OracleWorker.set_oracle_mode(worker,'oracle','/trace',True)
            self.assertEqual(scheduler.eviction_policy,'default')
            load.assert_called_once();self.assertEqual(trace.reset.call_count,2)
            scheduler.active=True
            with self.assertRaises(AssertionError):OracleWorker.set_oracle_mode(worker,'belady','/trace')
            self.assertEqual(scheduler.eviction_policy,'default')
            self.assertEqual(execution.cache.drain_transfers.call_count,2)

    def test_correctness_only_victim_audit_checks_belady_and_default_fallback(self):
        from types import SimpleNamespace
        import torch
        from residency.cache import TorchExpertStore, ExpertCache
        from residency.scheduler import ResidencyScheduler
        from residency.belady import FutureAccessIndex
        store=TorchExpertStore({(0,e):(torch.tensor([float(e)]),) for e in range(3)},8,device='cpu')
        cache=ExpertCache(store)
        cache.admit((0,0));cache.admit((0,1))
        scheduler=ResidencyScheduler(cache,layers=1,experts=3,predicted_per_layer=1,eviction_policy='belady')
        scheduler.current=0;scheduler.selected=set();scheduler.scores=None
        scheduler.oracle_trace=SimpleNamespace(active={},cursor=0,
            future_index=FutureAccessIndex([[(0,0)],[(0,1)]]),mode='replay')
        worker=SimpleNamespace(model_runner=SimpleNamespace(get_model=lambda:SimpleNamespace(
            _residency_execution=SimpleNamespace(scheduler=scheduler))))
        OracleWorker.set_belady_audit(worker,True)
        self.assertEqual(scheduler._victim(mandatory=True),(0,1))
        scheduler.oracle_trace.active=None
        self.assertEqual(scheduler._victim(mandatory=True),(0,0))
        audit=OracleWorker.set_belady_audit(worker,False)
        self.assertEqual(audit['belady_checks'],1);self.assertEqual(audit['fallback_checks'],1)
        self.assertEqual(audit['passes'],[0]);self.assertFalse(hasattr(worker,'_victim_before_audit'))
        scheduler._victim=lambda **kwargs:(0,99)
        OracleWorker.set_belady_audit(worker,True)
        with self.assertRaises(AssertionError):scheduler._victim(mandatory=True)
        OracleWorker.set_belady_audit(worker,False)

    def test_15_supported_of_16_total_and_prefill_fallback(self):
        row,start,expected=fixture()
        check_oracle(row,start,expected)

    def test_unexpected_missing_supported_pass_cannot_hide_in_fallback(self):
        row,start,expected=fixture()
        e=row['diagnostics']['measurement']['execution']
        e['oracle'].update(cursor=14,passes=34)
        e['lifecycle'].update(guided_passes=14,demand_fallbacks=3)
        e['fallback_reasons']['missing_or_mismatched_prediction']=2
        with self.assertRaises(AssertionError):check_oracle(row,start,expected)

    def test_incorrect_replay_and_extra_fallbacks_fail(self):
        row,start,expected=fixture()
        mutations=(lambda e:e['oracle'].update(remaining_records=1),
            lambda e:e['oracle'].update(active=True),
            lambda e:e['oracle'].update(rejected=6),
            lambda e:e['lifecycle'].update(guided_passes=14),
            lambda e:e['lifecycle'].update(demand_fallbacks=1),
            lambda e:e['lifecycle'].update(resets=1),
            lambda e:e['fallback_reasons'].update(verification_mismatch=1))
        for mutate in mutations:
            bad=deepcopy(row);mutate(bad['diagnostics']['measurement']['execution'])
            with self.assertRaises(AssertionError):check_oracle(bad,start,expected)
        for field,value in (('token_ids',[99]),):
            bad=deepcopy(row);bad[field]=value
            with self.assertRaises(AssertionError):check_oracle(bad,start,expected)
        bad=deepcopy(row);bad['diagnostics']['measurement']['speculation']['accepted_tokens']=8
        with self.assertRaises(AssertionError):check_oracle(bad,start,expected)

    def test_expected_matches_come_from_reference_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'reference.jsonl';trace=OracleTrace(path,'record')
            for seq in range(1,16):
                identity=dict(worker='source',generation=1,request_id='original',sequence=seq,
                    target_start=seq,tokens=[20,21],positions=[seq+1,seq+2])
                trace.begin(identity,[19,20,21],[seq,seq+1,seq+2])
                for layer in range(48):trace.layer(layer,[list(range(8))]*3)
                trace.finish()
            row,_,_=fixture()
            e=row['diagnostics']['measurement']['execution']
            e['oracle'].update(passes=15,rejected=2)
            row['start']={'oracle':dict(passes=0,rejected=0)}
            expected=oracle_expectations(row,path)
            self.assertEqual(expected['supported'],15)
            self.assertEqual(expected['total_verifications'],16)
            self.assertEqual(expected['fallbacks'],{'prefill':1,'missing_or_mismatched_prediction':1})
            # A missing trace entry must not silently redefine the supported set.
            lines=path.read_text().splitlines();path.write_text('\n'.join(lines[:-1])+'\n')
            with self.assertRaises(AssertionError):oracle_expectations(row,path)
