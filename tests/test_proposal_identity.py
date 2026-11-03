"""Fake producer/scheduler/consumer batches; no CUDA or vLLM initialization."""
import importlib.util
from pathlib import Path
import unittest

path=Path(__file__).resolve().parents[1]/'runtime/vllm/vllm/v1/worker/gpu/proposal_identity.py'
spec=importlib.util.spec_from_file_location('proposal_identity_fixture',path)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
ProposalTracker=module.ProposalTracker


class ProposalIdentityTests(unittest.TestCase):
    def setUp(self):
        self.t=ProposalTracker()
        self.t.start('a')

    def proposal(self):
        return self.t.publish('a',10,[31,32])

    def test_echo_survives_serialization_and_row_reordering(self):
        import json
        self.t.start('b')
        a=self.proposal(); b=self.t.publish('b',20,[41,42])
        echoed=json.loads(json.dumps({'b':b,'a':a}))
        self.t.begin_step(echoed)
        self.assertEqual(self.t.verify('b',[99,41,42],[20,21,22]),b)
        self.assertEqual(self.t.verify('a',[98,31,32],[10,11,12]),a)
        self.assertIsNone(self.t.verify('a',[98,31,32],[10,11,12]))
        next_value=self.t.publish('a',13,[51,52])
        self.assertGreater(next_value['sequence'],a['sequence'])

    def test_cancellation_reuse_and_stale_same_tokens(self):
        old=self.proposal();self.t.remove('a');self.t.start('a');new=self.proposal()
        self.assertNotEqual(new['generation'],old['generation'])
        self.t.begin_step({'a':old})
        self.assertIsNone(self.t.verify('a',[1,31,32],[10,11,12]))
        newer=self.proposal()
        self.t.begin_step({'a':new})
        self.assertIsNone(self.t.verify('a',[1,31,32],[10,11,12]))
        self.assertGreater(newer['sequence'],new['sequence'])

    def test_truncation_grammar_tokens_positions_prefill_and_profile(self):
        for tokens,positions,unsupported in [([1,31],[10,11],False),
            ([1,31,99],[10,11,12],False),([1,31,32],[11,12,13],False),
            ([1,31,32],[10,11,13],False),([1,31,32],[10,11,12],True)]:
            identity=self.proposal();self.t.begin_step({'a':identity})
            self.assertIsNone(self.t.verify('a',tokens,positions,unsupported=unsupported))
        identity=self.proposal();self.t.begin_step({'a':identity},unsupported=True)
        self.assertIsNone(self.t.verify('a',[1,31,32],[10,11,12]))

    def test_zero_drafts_missing_echo_and_unscheduled_rows(self):
        self.proposal()
        self.assertIsNone(self.t.publish('a',10,[]))
        self.assertFalse(self.t.pending)
        self.proposal();self.t.begin_step({})
        self.assertFalse(self.t.pending)
        self.assertIsNone(self.t.verify('a',[1,31,32],[10,11,12]))
        self.assertIsNone(self.t.publish('a',10,[-1,-1]))
        self.assertIsNone(self.t.publish('a',10,[1,2],unsupported=True))

    def test_actual_scheduler_update_functions_transport_and_trim(self):
        import ast
        import __future__
        from types import SimpleNamespace as NS
        source=path.parents[2]/'core/sched/scheduler.py'
        tree=ast.parse(source.read_text())
        scheduler=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Scheduler')
        methods=[n for n in scheduler.body if isinstance(n,ast.FunctionDef) and n.name in (
            'update_draft_token_ids','update_draft_token_ids_in_output')]
        namespace={}
        exec(compile(ast.Module(body=methods,type_ignores=[]),str(source),'exec',
                     flags=__future__.annotations.compiler_flag),namespace)
        identity=self.proposal()
        request=NS(is_finished=lambda:False,is_prefill_chunk=False,spec_token_ids=[])
        fake=NS(requests={'a':request},structured_output_manager=NS(validate_tokens=lambda r,t:t))
        drafts=NS(req_ids=['a'],draft_token_ids=[[31,32]],proposal_identities={'a':identity})
        namespace['update_draft_token_ids'](fake,drafts)
        self.assertEqual(request.residency_proposal_identity,identity)
        output=NS(scheduled_spec_decode_tokens={'a':[-1]},proposal_identities={})
        namespace['update_draft_token_ids_in_output'](fake,drafts,output)
        self.assertEqual(output.scheduled_spec_decode_tokens['a'],[31])
        self.assertEqual(output.proposal_identities['a'],identity)
        self.t.begin_step(output.proposal_identities)
        self.assertIsNone(self.t.verify('a',[1,31],[10,11]))

    def test_preparation_and_execution_errors_discard_metadata(self):
        tracker=self.t
        class FakeWorker:
            _residency_proposals=tracker
            @module.clear_identity_on_error
            def fail(self):
                raise RuntimeError('fake failure')
        for stage in ('preparation','execution'):
            identity=self.proposal();self.t.begin_step({'a':identity})
            if stage=='execution':
                self.t.verify('a',[1,31,32],[10,11,12])
            with self.assertRaises(RuntimeError):
                FakeWorker().fail()
            self.assertFalse(self.t.pending or self.t.staged or self.t.matched)


if __name__=='__main__':
    unittest.main()
