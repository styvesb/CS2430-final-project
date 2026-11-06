"""CPU-only tracing contracts; never initializes CUDA or a vLLM model."""
import copy
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import torch
from residency import execution_trace as xt
from residency.cache import ExpertCache, TorchExpertStore
from residency.scheduler import ResidencyScheduler
from residency.execution import execute_routed
from residency.transfer_lifecycle import TransferLifecycle, Attribution, ManualEvent
from residency.trace_report import merge, report, validate, finalize


class ExecutionTraceTests(unittest.TestCase):
    def setUp(self):
        self.previous=xt._sink
        self.temp=tempfile.TemporaryDirectory()
        self.directory=Path(self.temp.name)
        xt.configure(self.directory,'test',record_text=True)
        xt.select('test')
        xt.emit('request.submitted',__name__)

    def tearDown(self):
        xt._sink=self.previous
        self.temp.cleanup()

    def events(self):
        return merge([json.loads(r) for r in xt._sink.records])

    def test_schema_immutable_and_serialization(self):
        value={'ids':[1]};xt.emit('example',__name__,payload=value);value['ids'].append(2)
        e=self.events()[-1]
        self.assertEqual(e['payload']['ids'],[1])
        for key in ('wall_time_utc','thread_id','event_id','time_domain','host_monotonic_ns','schema_version'):
            self.assertIsNotNone(e[key])
        self.assertGreaterEqual(e['relative_ms'],0)

    def test_threads_and_parent_correlation(self):
        def work():
            with xt.scope('outer',__name__):
                with xt.scope('inner',__name__): pass
        threads=[threading.Thread(target=work) for _ in range(4)]
        for t in threads:t.start()
        for t in threads:t.join()
        events=self.events(); self.assertEqual(len({e['event_id'] for e in events}),len(events))
        for e in events:
            if e['event_type']=='inner.start':self.assertIsNotNone(e['parent_operation_id'])
        self.assertEqual([e['producer_sequence'] for e in events],list(range(1,len(events)+1)))

    def test_disabled_no_payload_gpu_or_files(self):
        xt._sink=None
        with patch.object(xt,'gpu_start',side_effect=AssertionError), patch.object(xt,'lifecycle_slots',side_effect=AssertionError):
            with xt.scope('disabled',__name__,gpu=True): pass
            xt.transition(None,'unused');xt.routing(0,[]);xt.cache_snapshot(None,'unused')
        self.assertEqual(list(self.directory.iterdir()),[])

    def test_caps_explicit_incomplete(self):
        xt.configure(self.directory,'test',max_events=3);xt.select('test')
        for _ in range(10):xt.emit('x',__name__)
        self.assertEqual(len(xt._sink.records),3)
        self.assertEqual(json.loads(xt._sink.records[-1])['event_type'],'trace.limit')

    def test_byte_cap(self):
        xt.configure(self.directory,'test',max_bytes=4096);xt.select('test')
        xt.emit('large',__name__,payload={'data':'x'*10000})
        self.assertLess(xt._sink.size,4096)
        self.assertTrue(xt._sink.capped)

    def test_pass_cap(self):
        xt._sink.max_passes=1
        xt.begin_pass('test',[1,2,3],[0,1,2]);xt.begin_pass('test',[1,2,3],[0,1,2])
        self.assertTrue(xt._sink.capped)

    def test_identity_selection(self):
        self.assertTrue(xt.select_internal('test-a0b1c2d3'))
        self.assertFalse(xt.select_internal('test-another'))

    def test_ranking_ties(self):
        rankings=xt.rankings([[1.,2.,2.,0.,0.,0.,0.,0.,0.] for _ in range(48)])
        self.assertEqual([r['expert_id'] for r in rankings[0]][:3],[1,2,0])

    def test_clock_uncertainty(self):
        events=self.events();other=copy.deepcopy(events[0]);other.update(producer_id='other',event_id='other:1',time_domain='different')
        events=merge(events+[other]);self.assertTrue(all(e['relative_ms'] is None for e in events))
        self.assertIn('clock uncertainty',report(events,validate(events)))

    def test_lifecycle_ready_and_generation_ownership(self):
        life=TransferLifecycle(1);a=Attribution('test',0,0)
        h=life.reserve((0,0),'speculative',a);write=ManualEvent();life.submit(h,write)
        dependencies=[];reader=life.acquire(h,establish_dependency=dependencies.append)
        self.assertEqual(dependencies,[write]); self.assertEqual(life.state(h).value,'LOADING')
        read=ManualEvent();life.release(h,reader,read);life.evict(h,reap=False)
        successor=life.reserve_ordered((0,1),'mandatory',a,h,lambda deps:None)
        done=ManualEvent();life.submit(successor,done);done.complete();life.poll()
        self.assertEqual(life.state(successor).value,'LOADING')
        write.complete();read.complete();life.poll()
        self.assertEqual(life.state(successor).value,'READY')
        events=self.events();self.assertFalse([i for i in validate(events) if i['level']=='violation'])
        transitions=[e['payload']['transition'] for e in events if e['event_type']=='cache.transition']
        self.assertIn('predecessor_retired',transitions);self.assertIn('ready',transitions)

    def test_validator_illegal_ready(self):
        life=TransferLifecycle(1);h=life.reserve((0,0),'mandatory',Attribution('test',0,0));xt.transition(life,'example',h)
        events=self.events();events[-1]['payload']['slots'][0]['state']='READY'
        self.assertTrue(any(i['level']=='violation' for i in validate(events)))

    def test_validator_token_violation_and_missing_boundary(self):
        xt.emit('tokens.decision',__name__,payload={'proposals':[1,2],'accepted_length':2,
            'accepted_prefix':[1,9],'sampled_tokens':[1,9,3],'first_rejected_position':None})
        issues=validate(self.events())
        self.assertTrue(any(i['level']=='violation' for i in issues)); self.assertTrue(any(i['level']=='gap' for i in issues))

    def test_simulated_execution_identical(self):
        def run(enabled):
            if not enabled:xt._sink=None
            weights={(l,e):(torch.tensor([float(e+1)]),) for l in range(2) for e in range(16)}
            store=TorchExpertStore(weights,8*4,device='cpu');cache=ExpertCache(store)
            scheduler=ResidencyScheduler(cache,layers=2,experts=16,lookahead=1,predicted_per_layer=8)
            loads=[];original=store.load
            def load(key,slot):loads.append((key,slot));original(key,slot)
            store.load=load
            scores=torch.arange(16).repeat(2,1).numpy();results=[]
            for _ in range(2):
                scheduler.begin_pass(scores)
                for layer in range(2):
                    ids=torch.tensor([list(range(8)),list(range(8,16))]);w=torch.ones((2,8))/8
                    x=torch.ones((2,1))
                    def kernel(x,buffers,w,ids):return (buffers[0][ids].squeeze(-1)*w).sum(1,keepdim=True)*x
                    results.append(execute_routed(scheduler,layer,x,w,ids,kernel).tolist())
                scheduler.end_pass()
            return results,loads,dict(cache.resident),cache.hits,cache.misses,cache.evictions
        traced=run(True);self.assertGreater(len(self.events()),1)
        plain=run(False);self.assertEqual(traced,plain)

    def test_gamma_rejected_before_import(self):
        from residency.execution_trace_runner import parser
        with self.assertRaises(SystemExit):parser().parse_args(['--gamma','3'])

    def test_redacted_prefill(self):
        xt._sink.record_text=False
        xt.begin_pass('test',[42,43],[0,1],prefill=True)
        xt.routing(0,[[0]*8,[1]*8])
        events=self.events()
        self.assertIsNone(events[-2]['payload']['tokens'])
        self.assertIsNone(events[-1]['payload']['rows'][0]['token_id'])
        self.assertNotIn('token_rows',events[-1])

    def test_synthetic_48_layer_report_and_linkage(self):
        from residency.trace_synthetic import generate
        events,issues=generate(self.directory/'fixture')
        self.assertFalse([i for i in issues if i['level']=='violation'])
        predictions=[e for e in events if e['event_type']=='prediction.publish']
        consumed={e['proposal_id']:e for e in events if e['event_type']=='prediction.consume'}
        for prediction in predictions:
            self.assertIsNone(prediction['consumer_pass_id'])
            if prediction['proposal_id'] in consumed:
                use=consumed[prediction['proposal_id']]
                self.assertNotEqual(prediction['origin_pass_id'],use['consumer_pass_id'])
                self.assertLess(prediction['host_monotonic_ns'],use['host_monotonic_ns'])
        self.assertEqual(len(consumed),2)
        self.assertEqual(len(predictions),3)
        routes=[e for e in events if e['event_type']=='router.rows']
        self.assertEqual(len(routes),96)
        text=(self.directory/'fixture/execution_report.md').read_text()
        for expected in ('## A.','## B.','## C.','## D.','## E.','Layer 47','127','first rejection','LOADING','fixture-token'):
            self.assertIn(expected,text)
        self.assertNotIn('```json',text)
        self.assertEqual(len((self.directory/'fixture/execution_trace.jsonl').read_text().splitlines()),len(events))

    def test_cross_process_causal_order_without_clock_subtraction(self):
        events=self.events()
        p=copy.deepcopy(events[0]);p.update(producer_id='z',producer_sequence=1,event_id='z:1',time_domain='other',event_type='proposal.publish',proposal_id='p',payload={'identity':{'tokens':[1,2]}})
        child=copy.deepcopy(events[0]);child.update(producer_id='a',producer_sequence=1,event_id='a:1',event_type='target.inputs',proposal_id='p',payload={'tokens':[9,1,2],'positions':[0,1,2]})
        result=merge([child,p]);self.assertEqual([e['event_id'] for e in result],['z:1','a:1'])
        self.assertTrue(all(e['relative_ms'] is None for e in result))

    def test_failed_and_canceled_lifecycle(self):
        life=TransferLifecycle(1);a=Attribution('test',0,0)
        h=life.reserve((0,0),'mandatory',a);life.evict(h)
        h=life.reserve((0,1),'mandatory',a);done=ManualEvent();life.submit(h,done);done.complete('synthetic failure');life.poll()
        self.assertEqual(life.snapshot()['states'],['EMPTY'])
        transitions=[e['payload']['transition'] for e in self.events() if e['event_type']=='cache.transition']
        self.assertIn('failed',transitions);self.assertIn('empty',transitions)

    def test_prediction_linkage_and_emission(self):
        identity=dict(worker='w',generation=0,sequence=1,tokens=[1,2])
        pid=xt.proposal_key(identity)
        xt.emit('proposal.publish',__name__,proposal_id=pid,payload={'identity':identity})
        xt.emit('prediction.publish',__name__,proposal_id=pid,payload={'rankings':xt.rankings([[float(i) for i in range(128)]]*48)})
        xt.begin_pass('test',[9,1,2],[0,1,2],proposal=identity)
        xt.emit('prediction.consume',__name__,proposal_id=pid)
        xt.emit('tokens.decision',__name__,payload={'proposals':[1,2],'accepted_length':1,'accepted_prefix':[1],'sampled_tokens':[1,3],'first_rejected_position':1})
        xt.emit('tokens.emitted',__name__,payload={'token_ids':[1]})
        xt.emit('request.completed',__name__,payload={'token_ids':[1]})
        self.assertFalse([i for i in validate(self.events()) if i['level']=='violation'])

    def test_fake_cuda_brackets_resolve_only_at_postprocessing(self):
        calls=[]
        class Event:
            def __init__(self,**kwargs):self.timing=kwargs['enable_timing']
            def record(self,stream):calls.append('record')
            def synchronize(self):calls.append('wait')
            def elapsed_time(self,end):return 1.25
        class Stream:
            device='cuda:0';cuda_stream=7
        with patch('torch.cuda.is_initialized',return_value=True),patch('torch.cuda.Event',Event),patch('torch.cuda.current_stream',return_value=Stream()):
            with xt.scope('fake.kernel',__name__,gpu=True):self.assertNotIn('wait',calls)
            self.assertNotIn('wait',calls)
            xt.resolve_gpu()
        duration=self.events()[-1]
        self.assertEqual(duration['measurement_kind'],'cuda_elapsed')
        self.assertEqual(duration['payload']['duration_ms'],1.25)

    def test_consecutive_origin_and_consumer_associations(self):
        from residency.trace_report import validate_associations
        xt.begin_pass('test',[9],[0])
        for n in range(1,4):
            identity=dict(worker='w',generation=0,sequence=n,tokens=[n,n+1])
            pid=xt.proposal_key(identity)
            xt._sink.context['proposal_id']=pid
            xt.emit('proposal.publish',__name__,proposal_id=pid,payload={'identity':identity})
            xt.emit('ridge.project.start',__name__)
            xt.emit('prediction.publish',__name__,proposal_id=pid,payload={'rankings':xt.rankings([[1.]*128]*48)})
            published=self.events()[-1]
            self.assertEqual(published['origin_pass_id'],f'test/pass{n}')
            self.assertIsNone(published['consumer_pass_id'])
            self.assertIsNone(published['verification_pass_id'])
            if n<3:
                xt.begin_pass('test',[9,n,n+1],[0,1,2],proposal=identity)
                xt.emit('prediction.consume',__name__,proposal_id=pid)
                self.assertEqual(self.events()[-1]['consumer_pass_id'],f'test/pass{n+1}')
        events=self.events()
        self.assertEqual(validate_associations(events),[])
        broken=copy.deepcopy(events)
        consume=next(e for e in broken if e['event_type']=='prediction.consume')
        consume['consumer_pass_id']='test/pass1'
        self.assertTrue(any(i['level']=='violation' for i in validate_associations(broken)))
        consume['consumer_pass_id']=None
        self.assertTrue(any('unresolved consumer' in i['message'] for i in validate_associations(broken)))
        self.assertIsNone(events[-1]['consumer_pass_id'])  # final prediction is unused

    def test_prefill_exclusion_and_wrong_prediction_origin(self):
        from residency.trace_report import validate_associations
        xt.begin_pass('test',[9],[0],prefill=True)
        xt.emit('draft.proposed',__name__,payload={'prefill':True,'token_ids':[1,2]})
        self.assertIsNone(self.events()[-1]['proposal_id'])
        identity=dict(worker='w',generation=0,sequence=1,tokens=[1,2]);pid=xt.proposal_key(identity)
        xt.emit('proposal.publish',__name__,proposal_id=pid,payload={'identity':identity})
        xt.emit('prediction.publish',__name__,proposal_id=pid,payload={'rankings':xt.rankings([[1.]*128]*48)})
        xt.emit('prediction.consume',__name__,proposal_id=pid)
        self.assertTrue(any('prefill' in i['message'] for i in validate_associations(self.events())))
        events=self.events();events[-2]['origin_pass_id']='wrong'
        self.assertTrue(any('origin differs' in i['message'] for i in validate_associations(events)))

    def test_acceptance_counts_and_output_truncation(self):
        for accepted in (0,1,2):
            with self.subTest(accepted=accepted):
                xt._sink.records.clear()
                sampled=[10,11][:accepted]+[20]
                xt.emit('tokens.decision',__name__,payload={'proposals':[10,11],
                    'accepted_length':accepted,'accepted_prefix':[10,11][:accepted],
                    'first_rejected_position':accepted if accepted<2 else None,
                    'discarded_suffix':[10,11][accepted+1:] if accepted<2 else [],
                    'replacement':20 if accepted<2 else None,'bonus':20 if accepted==2 else None,
                    'sampled_tokens':sampled})
                xt.emit('tokens.emitted',__name__,payload={'token_ids':sampled[:1]})
                xt.emit('request.completed',__name__,payload={'token_ids':sampled[:1]})
                events=self.events();issues=validate(events)
                self.assertFalse([i for i in issues if i['level']=='violation'])
                text=report(events,issues)
                self.assertIn(f'Accepted speculative tokens: {accepted}',text)
                self.assertIn('Emitted',text)
                if accepted==0:
                    self.assertIn('rejected token 10',text)
                    self.assertIn('discarded speculative suffix [11]',text)



if __name__=='__main__':unittest.main()
