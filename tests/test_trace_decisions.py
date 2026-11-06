"""Placeholder interpretation must be supported by actual target input evidence."""
import copy
import unittest
from residency.trace_report import decision_payload, compact_report

class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.target=dict(event_id='p:1',producer_id='p',host_monotonic_ns=1,proposal_id='q',payload=dict(tokens=[576,6722,315],positions=[7,8,9],phase='verification'))
        self.event=dict(event_id='p:2',producer_id='p',host_monotonic_ns=2,proposal_id='q',verification_pass_id='pass4',payload=dict(proposals=[-1,-1],accepted_length=2,accepted_prefix=[-1,-1],discarded_suffix=[],sampled_tokens=[6722,315,279]))
    def test_resolve_preserves_original_and_checks_prefix(self):
        original=copy.deepcopy(self.event)
        p=decision_payload(self.event,{'pass4':self.target})
        self.assertEqual(p['accepted_prefix'],p['sampled_tokens'][:2])
        self.assertEqual(p['evidence_event_id'],'p:1')
        self.assertEqual(self.event,original)
    def test_missing_or_mismatched_evidence_is_not_resolved(self):
        self.assertIs(decision_payload(self.event,{}),self.event['payload'])
        for field,value in [('proposal_id','wrong'),('producer_id','wrong'),('host_monotonic_ns',3)]:
            target=copy.deepcopy(self.target);target[field]=value
            self.assertIs(decision_payload(self.event,{'pass4':target}),self.event['payload'])
    def test_real_token_mismatch_is_retained(self):
        self.event['payload']['proposals']=[9,8]
        self.assertEqual(decision_payload(self.event,{'pass4':self.target})['proposals'],[9,8])
    def test_rejection_uses_observed_values(self):
        self.event['payload'].update(accepted_length=0,accepted_prefix=[],sampled_tokens=[13])
        p=decision_payload(self.event,{'pass4':self.target})
        self.assertEqual(p['proposals'],[6722,315]);self.assertEqual(p['discarded_suffix'],[315])
    def test_validator_keeps_real_sampled_prefix_violation(self):
        from residency import execution_trace as xt
        from residency.trace_report import merge, validate
        from tempfile import TemporaryDirectory
        old=xt._sink
        try:
            with TemporaryDirectory() as directory:
                sink=xt.configure(directory,'test');xt.select('test')
                xt.emit('target.inputs',__name__,verification_pass_id='pass4',proposal_id='q',payload=self.target['payload'])
                bad=copy.deepcopy(self.event['payload']);bad['sampled_tokens']=[9,315,279]
                xt.emit('tokens.decision',__name__,verification_pass_id='pass4',proposal_id='q',payload=bad)
                import json
                events=merge([json.loads(r) for r in sink.records])
                self.assertTrue(any(i['message']=='Invalid accepted prefix' for i in validate(events)))
                events[-1]['payload']['sampled_tokens']=[6722,315,279]
                self.assertFalse(any(i['message']=='Invalid accepted prefix' for i in validate(events)))
        finally:xt._sink=old

    def test_compact_report_retains_incomplete_warning(self):
        text=compact_report([],[],str)
        self.assertIn('Incomplete capture',text)
        self.assertIn('not a proven final snapshot',text)
        self.assertLess(len(text),5000)
