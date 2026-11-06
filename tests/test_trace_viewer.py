"""CPU-only read-only viewer tests; fixtures contain no models or GPU imports."""
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen, Request
from residency.trace_viewer import Store, build_index, handler


class ViewerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.trace=self.root/'trace.jsonl';self.index=self.root/'index.sqlite'
        events=[]
        kinds=['request.core_received','target.inputs','prediction.publish','prediction.consume','router.rows','cache.transition','tokens.decision','tokens.emitted']
        for i,kind in enumerate(kinds,1):
            e=dict(sequence=i,event_id=f'p:{i}',producer_id='p',producer_sequence=i,pid=123,
                event_type=kind,verification_pass_id='r/pass1',origin_pass_id=None,consumer_pass_id=None,
                layer_id=0,expert_id=None,cache_slot_id=None,proposal_id='q',transfer_id=None,
                operation_id='op' if i==2 else None,parent_operation_id='op' if i==5 else None,
                measurement_kind='host_observation',host_monotonic_ns=i*1000000,time_domain='CLOCK_MONOTONIC:test',
                wall_time_utc='2026-11-06T00:00:00Z',relative_ms=None,dependencies=[],payload={})
            if kind=='target.inputs':e['payload']=dict(tokens=[1,2,3],positions=[5,6,7],phase='verification')
            if kind=='prediction.publish':e['payload']=dict(rankings=[[dict(expert_id=j,score=j/10) for j in range(8)] for _ in range(48)])
            if kind=='router.rows':e['payload']=dict(rows=[dict(position=6,token_id=2,experts=[17,18])])
            if kind=='cache.transition':e.update(expert_id=17,cache_slot_id=3,transfer_id='load1');e['payload']=dict(transition='evict',slots=[dict(slot_id=3,state='RETIRING')])
            if kind=='tokens.decision':e['payload']=dict(proposals=[-1,-1],accepted_length=2,accepted_prefix=[-1,-1],discarded_suffix=[],sampled_tokens=[2,3,4])
            if kind=='tokens.emitted':e['payload']=dict(token_ids=[2],stopped=True)
            events.append(e)
        self.events=events;self.trace.write_text(''.join(json.dumps(e)+'\n' for e in events));self.before=self.trace.read_bytes();self.store=Store(self.trace,self.index)

    def tearDown(self):
        self.assertEqual(self.trace.read_bytes(),self.before)
        self.temp.cleanup()

    def test_pages_both_directions_and_limits(self):
        self.assertEqual([e['sequence'] for e in self.store.page({'limit':3})['events']],[1,2,3])
        self.assertEqual([e['sequence'] for e in self.store.page({'limit':3,'cursor':3})['events']],[4,5,6])
        self.assertEqual([e['sequence'] for e in self.store.page({'limit':3,'cursor':4,'direction':'previous'})['events']],[1,2,3])
        self.assertEqual(self.store.page({'cursor':8})['events'],[])
        self.assertNotIn('payload',self.store.page({})['events'][0])

    def test_filters_nested_membership_and_search(self):
        self.assertEqual([e['sequence'] for e in self.store.page({'expert':'17'})['events']],[5,6])
        self.assertEqual([e['sequence'] for e in self.store.page({'position':'6'})['events']],[2,5])
        self.assertEqual(self.store.page({'slot':'3','transfer':'load1'})['events'][0]['sequence'],6)
        self.assertEqual(self.store.page({'q':'evict'})['events'][0]['sequence'],6)
        self.assertEqual(self.store.page({'q':"' or 1=1 --"})['events'],[])
        self.assertEqual(self.store.page({'from':3,'to':3})['events'][0]['sequence'],3)

    def test_payload_links_decision_and_layers(self):
        self.assertEqual(self.store.event(5)['event'],self.events[4])
        self.assertEqual(self.store.event(5)['links']['Parent operation events']['value'],'op')
        self.assertEqual(self.store.event(7)['decision_interpretation']['accepted_prefix'],[2,3])
        self.assertEqual(len(self.store.event(3)['event']['payload']['rankings']),48)
        layers=self.store.layers({'pass':'r/pass1'})
        self.assertEqual(len(layers),1);self.assertEqual(layers[0]['events'],8)
        self.assertEqual(layers[0]['routes'],1)
        self.assertIn('Missing request.completed',self.store.meta['gaps'])

    def test_index_reuse_and_source_identity(self):
        self.assertEqual(build_index(self.trace,self.index),self.store.meta)
        with self.assertRaises(ValueError):build_index(self.trace,self.trace)
        # Modify the disposable fixture, then restore it before teardown.
        self.trace.write_bytes(self.before+b'\n')
        with self.assertRaises(ValueError):Store(self.trace,self.index)
        with self.assertRaises(ValueError):self.store.event(1)
        self.trace.write_bytes(self.before)

    def test_http_read_only_and_errors(self):
        server=ThreadingHTTPServer(('127.0.0.1',0),handler(self.store))
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        base=f'http://127.0.0.1:{server.server_port}'
        try:
            with urlopen(base+'/api/events?limit=2') as response:
                self.assertEqual(len(json.load(response)['events']),2)
            with urlopen(base+'/') as response:self.assertIn(b'Simple View',response.read())
            with urlopen(base+'/advanced') as response:self.assertIn(b'Full original event JSON',response.read())
            with urlopen(base+'/api/simple/catalog') as response:self.assertEqual(json.load(response)['layers'],[0])
            with urlopen(base+'/api/simple/view?request=(unrecorded)&pass=r%2Fpass1&layer=0') as response:
                self.assertEqual(json.load(response)['layer'],0)
            with urlopen(base+'/api/simple/residency?request=(unrecorded)') as response:
                self.assertTrue(json.load(response)['observations'])
            for endpoint,code in [('/api/event?sequence=999',400),('/missing',404),('/api/events?cursor=bad',400)]:
                with self.assertRaises(HTTPError) as error:urlopen(base+endpoint)
                self.assertEqual(error.exception.code,code);error.exception.close()
            with self.assertRaises(HTTPError) as error:urlopen(Request(base+'/',data=b'x',method='POST'))
            self.assertEqual(error.exception.code,501);error.exception.close()
        finally:server.shutdown();server.server_close();thread.join()
