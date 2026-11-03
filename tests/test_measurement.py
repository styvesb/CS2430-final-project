"""Fake clocks/CPU tensors only; instrumentation must not add device fences."""
from types import SimpleNamespace as NS
from unittest.mock import Mock,patch
import unittest
import numpy as np
import torch
from residency.measurement import RequestClock,audit_accounting
from residency.cache import TorchExpertStore,ExpertCache
from residency.scheduler import ResidencyScheduler
from residency.performance_eval import request


class MeasurementTests(unittest.TestCase):
    def test_bursts_and_clock_boundaries(self):
        ticks=iter([0,10_000_000,30_000_000,35_000_000])
        timer=RequestClock(lambda:next(ticks))
        timer.observe(1);timer.observe(1);timer.observe(4)
        result=timer.finish()
        self.assertEqual(result['request_latency_ms'],35)
        self.assertEqual(result['ttft_ms'],10)
        self.assertEqual(result['decode_delivery_ms'],20)
        self.assertEqual(result['completion_tail_ms'],5)
        self.assertEqual(len(result['delivery_events']),2)
        self.assertEqual(result['output_tokens'],4)

    def test_empty_and_non_cumulative(self):
        timer=RequestClock(iter([0,100]).__next__)
        self.assertIsNone(timer.finish()['ttft_ms'])
        timer=RequestClock(iter([0,100]).__next__);timer.observe(3)
        with self.assertRaises(ValueError):timer.observe(1)

    def test_prefetched_demand_hit_does_not_load_again(self):
        weights={(0,e):(torch.tensor([float(e)]),) for e in range(8)}
        store=TorchExpertStore(weights,32,device='cpu');cache=ExpertCache(store)
        scheduler=ResidencyScheduler(cache,layers=1,experts=8,predicted_per_layer=8)
        scheduler.begin_pass(np.zeros((1,8)));scheduler.prepare_layer(0)
        scheduler.ensure_experts(0,range(8));scheduler.finish_layer(0);scheduler.end_pass()
        self.assertEqual(cache.loads,8)
        self.assertEqual(scheduler.metrics['mandatory_loads'],0)
        self.assertEqual(scheduler.metrics['demand_hits_on_speculative_load'],8)
        m=scheduler.metrics
        self.assertEqual(m['mandatory_admission_ns'],0)
        self.assertEqual(m['planning_admission_ns'],m['planning_control_ns']+m['speculative_admission_ns']+m['planning_release_wait_ns'])
        account=dict(scheduler=scheduler.metrics,cache_loads=cache.loads,cache_misses=cache.misses)
        self.assertTrue(audit_accounting(account,4))
        account['cache_loads']+=1
        with self.assertRaises(ValueError):audit_accounting(account,4)

    def test_store_timing_reuses_existing_fences(self):
        store=TorchExpertStore({(0,0):(torch.zeros(1),)},4,device='cpu')
        store.synchronize=Mock()
        store.load((0,0),0)
        self.assertEqual(store.synchronize.call_count,2)
        self.assertTrue(all(value>=0 for value in store.timing.values()))

    def test_frontend_stream_uses_engine_not_final_only_enqueue(self):
        class Engine:
            def add_request(self,request_id,prompt,params):
                self.request_id=request_id;self.index=0;return request_id
            def has_unfinished_requests(self):return self.index<2
            def step(self):
                self.index+=1
                return [NS(request_id=self.request_id,finished=self.index==2,
                           outputs=[NS(token_ids=list(range(self.index)))])]
        llm=NS(llm_engine=Engine(),enqueue=Mock(side_effect=AssertionError('FINAL_ONLY')))
        result,timing=request(llm,'fixture',None)
        self.assertTrue(result.finished)
        self.assertEqual(timing['output_tokens'],2)
        self.assertEqual(len(timing['delivery_events']),2)

    def test_stream_filters_external_id_and_times_matching_deliveries(self):
        class Engine:
            def add_request(self,request_id,prompt,params):
                self.external_id=request_id;self.internal_id=request_id+'-internal'
                self.index=0
                return self.internal_id
            def has_unfinished_requests(self):return self.index<2
            def step(self):
                self.index+=1
                matching=NS(request_id=self.external_id,finished=self.index==2,
                            outputs=[NS(token_ids=list(range(1 if self.index==1 else 4)))])
                if matching.finished:self.final=matching
                # Even finished outputs and outputs carrying the returned
                # internal ID must not affect this request's tokens or clock.
                return [NS(request_id=self.internal_id,finished=True,
                           outputs=[NS(token_ids=list(range(99)))]),
                        matching,NS(request_id='unrelated',finished=True,
                                    outputs=[NS(token_ids=list(range(100)))])]
        engine=Engine()
        ticks=iter([0,10_000_000,30_000_000,35_000_000])
        with patch('residency.performance_eval.RequestClock',
                   side_effect=lambda:RequestClock(lambda:next(ticks))):
            result,timing=request(NS(llm_engine=engine),'fixture',None)
        self.assertNotEqual(engine.external_id,engine.internal_id)
        self.assertIs(result,engine.final)
        self.assertEqual(timing['output_tokens'],4)
        self.assertEqual(timing['ttft_ms'],10)
        self.assertEqual(timing['decode_delivery_ms'],20)
        self.assertEqual(timing['request_latency_ms'],35)
        self.assertEqual(timing['completion_tail_ms'],5)
        self.assertEqual(timing['amortized_decode_ms_per_token_after_first'],20/3)
        self.assertEqual(timing['delivery_events'],[
            dict(elapsed_ms=10,cumulative_tokens=1),
            dict(elapsed_ms=30,cumulative_tokens=4)])

    def test_incomplete_streams_raise_without_matching_final_output(self):
        for case in ('partial','unrelated_final','empty_final','no_outputs'):
            with self.subTest(case=case):
                class Engine:
                    def add_request(self,request_id,prompt,params):
                        self.external_id=request_id;self.done=False
                        return request_id+'-internal'
                    def has_unfinished_requests(self):return not self.done
                    def step(self):
                        self.done=True
                        if case=='no_outputs':return []
                        return [NS(request_id='unrelated' if case=='unrelated_final' else self.external_id,
                                   finished=case!='partial',
                                   outputs=[] if case=='empty_final' else [NS(token_ids=[1])])]
                with self.assertRaisesRegex(RuntimeError,'No final output'):
                    request(NS(llm_engine=Engine()),'fixture',None)

    def test_frozen_plan_rejects_split_or_budget_changes(self):
        import json,tempfile
        from pathlib import Path
        from residency.performance_eval import prepare,load_plan
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'plan';prepare(output,pilot=True)
            path=output/'manifest.json';original=json.loads(path.read_text())
            self.assertEqual(load_plan(path)['prompts'][0]['split'],'validation')
            for mutation in ('cache','split','protocol'):
                data=json.loads(json.dumps(original))
                if mutation=='cache':data['cache_bytes']*=2
                elif mutation=='split':data['prompts'][0]['split']='test'
                else:data['protocol']='unknown'
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):load_plan(path)

    def test_disabled_observer_does_not_consume_or_reject(self):
        import test_proposal_identity as identities
        tracker=identities.ProposalTracker();tracker.start('a')
        observer=NS(enabled=False,guided=False,consume=Mock(side_effect=AssertionError('disabled')),
                    retain=Mock(),discard=Mock())
        tracker.observer=observer
        envelope=tracker.publish('a',10,[31,32]);tracker.begin_step({'a':envelope})
        self.assertEqual(tracker.verify('a',[9,31,32],[10,11,12]),envelope)
        observer.consume.assert_not_called()
