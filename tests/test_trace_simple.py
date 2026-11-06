"""CPU-only Simple View extraction, causality, and real recovered trace checks."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from residency.trace_viewer import Store
from residency.trace_simple import catalog, passes, simple, residency, changed_slots, transfers


class SimpleTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.trace=self.root/'events.jsonl'
        self.events=[]
        def add(kind,payload=None,**kw):
            i=len(self.events)+1
            e=dict(sequence=i,event_id=f'producer:{i}',producer_id='producer',producer_sequence=i,pid=1,
                request_id='req',event_type=kind,verification_pass_id='p1',origin_pass_id=None,
                consumer_pass_id=None,proposal_id=None,layer_id=2,expert_id=None,cache_slot_id=None,
                transfer_id=None,host_monotonic_ns=i*1000,wall_time_utc='2026-11-06T00:00:00Z',
                time_domain='CLOCK_MONOTONIC:shared',measurement_kind='host_observation',payload=payload or {})
            e.update(kw);self.events.append(e);return e
        self.add=add
        slots=[dict(slot_id=i,state='EMPTY',layer_id=None,expert_id=None) for i in range(3)]
        add('cache.snapshot',dict(transition='request.initial',slots=copy.deepcopy(slots)))
        add('target.inputs',dict(tokens=[1],positions=[0],phase='prefill'))
        add('draft.invocation.start',verification_pass_id=None,origin_pass_id='p1')
        add('draft.proposed',dict(token_ids=[7,8],target_start=1),verification_pass_id=None,origin_pass_id='p1',proposal_id='q')
        add('proposal.publish',dict(identity=dict(tokens=[7,8],positions=[2,3])),verification_pass_id=None,origin_pass_id='p1',proposal_id='q')
        add('ridge.input.available',dict(shape=[2,4]),verification_pass_id=None,origin_pass_id='p1',proposal_id='q')
        add('ridge.project.end',dict(duration_ns=10),verification_pass_id=None,origin_pass_id='p1',proposal_id='q')
        add('prediction.publish',dict(rankings=[[dict(expert_id=j,score=1-j/10) for j in range(8)] for _ in range(6)]),verification_pass_id=None,origin_pass_id='p1',proposal_id='q')
        add('transfer.enqueue',dict(reason='speculative'),expert_id=7,cache_slot_id=0,transfer_id='load1')
        slots[0]=dict(slot_id=0,state='LOADING',layer_id=2,expert_id=7,generation=1)
        add('cache.transition',dict(transition='submit',slots=copy.deepcopy(slots)),expert_id=7,cache_slot_id=0,transfer_id='load1')
        add('target.inputs',dict(tokens=[5,7,8],positions=[1,2,3],phase='verification'),verification_pass_id='p2',proposal_id='q')
        add('prediction.consume',verification_pass_id='p2',origin_pass_id='p1',consumer_pass_id='p2',proposal_id='q')
        add('moe.layer.start',verification_pass_id='p2')
        add('cache.snapshot',dict(transition='moe.entry',slots=copy.deepcopy(slots)),verification_pass_id='p2')
        add('router.rows',dict(rows=[dict(position=2,token_id=7,experts=[7,10])]),verification_pass_id='p2')
        add('cache.demand',dict(state='LOADING'),expert_id=7,verification_pass_id='p2')
        add('cache.transition',dict(transition='acquire',safe_via_dependency=True,slots=copy.deepcopy(slots)),expert_id=7,cache_slot_id=0,transfer_id='load1',verification_pass_id='p2')
        add('cache.transition',dict(transition='completion_observed',slots=copy.deepcopy(slots)),expert_id=7,cache_slot_id=0,transfer_id='load1',verification_pass_id='p2')
        slots[0]['state']='READY'
        add('cache.transition',dict(transition='ready',slots=copy.deepcopy(slots)),expert_id=7,cache_slot_id=0,transfer_id='load1',verification_pass_id='p2')
        add('moe.layer.end',verification_pass_id='p2')
        add('tokens.decision',dict(proposals=[-1,-1],accepted_length=2,accepted_prefix=[-1,-1],discarded_suffix=[],sampled_tokens=[7,8,9]),verification_pass_id='p2',proposal_id='q')
        add('tokens.emitted',dict(token_ids=[7]),verification_pass_id='p2')
        add('moe.layer.start',verification_pass_id='other',layer_id=5,request_id='other-request')
        self.save()
    def save(self):
        self.trace.write_text(''.join(json.dumps(e)+'\n' for e in self.events))
        self.store=Store(self.trace,self.root/('index'+str(len(list(self.root.glob('index*'))))+'.sqlite'))
    def tearDown(self):self.temp.cleanup()
    def test_proposal_origin_and_chronological_order(self):
        d=simple(self.store,'req','p2',2)
        self.assertEqual(d['origin'],'p1');self.assertIn('explicit',d['correlation'])
        times=[e['host_monotonic_ns'] for e in d['timeline']]
        self.assertEqual(times,sorted(times))
        draft=next(e for e in d['timeline'] if e['event_type']=='draft.proposed')
        self.assertEqual(draft['origin_pass_id'],'p1');self.assertIsNone(draft['verification_pass_id'])
        self.assertEqual(d['decisions'][0]['interpretation']['accepted_prefix'],[7,8])
    def test_routing_and_rankings(self):
        d=simple(self.store,'req','p2',2)
        self.assertEqual(len(d['ranking']),8);self.assertEqual(d['ranking'][7]['score'],1-7/10)
        self.assertEqual(d['routes'][0]['position'],2);self.assertEqual(d['routes'][0]['matches'],[7])
    def test_prefetch_lifecycle_does_not_conflate_submission_completion(self):
        t=simple(self.store,'req','p2',2)['transfers'][0]
        self.assertEqual(t['reason'],'speculative')
        self.assertLess(t['start']['sequence'],t['completion_observed']['sequence'])
        self.assertLess(t['completion_observed']['sequence'],t['ready']['sequence'])
        self.assertEqual(t['readiness'],'not observed READY before need')
        self.assertIsNotNone(t['dependency']);self.assertIn('physical stall unknown',t['wait'])
    def test_ready_at_need_differs_from_submission_only(self):
        events=copy.deepcopy(self.events)
        next(e for e in events if e['event_type']=='cache.demand')['payload']['state']='READY'
        next(e for e in events if e['payload'].get('transition')=='acquire')['payload']['safe_via_dependency']=False
        t=transfers(events,'p2')[0]
        self.assertEqual(t['readiness'],'READY at recorded demand');self.assertIsNone(t['dependency'])
        events=[e for e in events if e['payload'].get('transition') not in ('ready','completion_observed')]
        next(e for e in events if e['event_type']=='cache.demand')['payload']['state']='LOADING'
        t=transfers(events,'p2')[0]
        self.assertIsNone(t['completion_observed']);self.assertEqual(t['readiness'],'not observed READY before need')

    def test_cache_states_and_deltas(self):
        rows=residency(self.store,dict(request='req'))['observations']
        self.assertEqual(rows[0]['capacity'],3)
        submit=next(r for r in rows if r['transition']=='submit')
        self.assertEqual(len(submit['delta']),1);self.assertEqual(submit['delta'][0]['state'],'LOADING')
        ready=next(r for r in rows if r['transition']=='ready')
        self.assertEqual(ready['counts']['READY'],1)
        d=simple(self.store,'req','p2',2)
        self.assertLess(d['snapshots']['last_before_exit']['sequence'],d['snapshots']['exit']['sequence'])
    def test_dynamic_configuration_and_request_isolation(self):
        self.assertEqual(catalog(self.store)['layers'],[2,5]);self.assertEqual(len(passes(self.store,'req')),2)
        self.assertEqual(len(passes(self.store,'other-request')),0)
        self.assertTrue(all(e['verification_pass_id']!='other' for e in simple(self.store,'req','p2',2)['timeline']))
    def test_incomplete_and_unaligned(self):
        self.events=[e for e in self.events if e['event_type'] not in ('prediction.publish','moe.layer.end','tokens.decision')]
        for i,e in enumerate(self.events,1):e['sequence']=i
        self.events[2]['time_domain']='unaligned:worker'
        self.save();d=simple(self.store,'req','p2',2)
        self.assertIsNone(d['ranking']);self.assertEqual(d['decisions'],[]);self.assertFalse(d['compatible_clock'])
        self.assertTrue(any('layer finish' in m for m in d['missing']))
    def test_demand_load_and_producer_isolation(self):
        events=copy.deepcopy(self.events)
        enqueue=next(e for e in events if e['event_type']=='transfer.enqueue');enqueue['payload']['reason']='mandatory'
        second=copy.deepcopy(enqueue);second.update(producer_id='another',verification_pass_id='p2',sequence=100,event_id='another:1')
        grouped=transfers(events+[second],'p2')
        self.assertEqual(len(grouped),2);self.assertTrue(all(g['reason']=='mandatory' for g in grouped))
    def test_missing_timestamp_is_explicit(self):
        next(e for e in self.events if e['event_type']=='ridge.project.end')['host_monotonic_ns']=None
        self.save();d=simple(self.store,'req','p2',2)
        self.assertFalse(d['compatible_clock'])
        self.assertTrue(any('host timestamps unavailable' in m for m in d['missing']))
    def test_proposal_input_contradiction_is_not_hidden(self):
        next(e for e in self.events if e['event_type']=='proposal.publish')['payload']['identity']['tokens']=[99,98]
        self.save();d=simple(self.store,'req','p2',2)
        self.assertIsNone(d['ranking']);self.assertIn('contradicts',d['correlation'])

    def test_prefill_no_ridge_is_explicit(self):
        d=simple(self.store,'req','p1',2)
        self.assertIsNone(d['origin']);self.assertIsNone(d['ranking']);self.assertTrue(d['missing'])


REAL=Path('experiments/execution_traces/20261106T024604.562603Z/offline_recovery/execution_trace.jsonl')
@unittest.skipUnless(REAL.exists(),'Recovered GPU trace not available')
class RecoveredTraceTests(unittest.TestCase):
    def test_existing_gpu_trace(self):
        s=Store(REAL,REAL.with_suffix('.viewer-v2.sqlite'));info=catalog(s)
        self.assertEqual(len(info['layers']),48);request=info['requests'][0];targets=passes(s,request)
        self.assertEqual(len(targets),4)
        for i in (1,2,3):
            d=simple(s,request,targets[i]['verification_pass_id'],24)
            self.assertEqual(d['origin'],targets[i-1]['verification_pass_id'])
            self.assertEqual(d['ranking'] is not None,i>=2)
            self.assertEqual(len(d['routes']),3)
            self.assertEqual(d['decisions'][0]['interpretation']['accepted_length'],2 if i==3 else 0)
        for layer in (0,47):
            d=simple(s,request,targets[3]['verification_pass_id'],layer)
            self.assertEqual(len(d['ranking']),8);self.assertEqual(len(d['routes']),3)
