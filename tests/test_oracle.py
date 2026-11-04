"""CPU-only Oracle-K8 ranking, exact routing and lifecycle contracts."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock
import numpy as np
import torch
from residency.oracle import OracleTrace, ranked_scores, semantic, configured_trace, begin_verified
from residency.cache import TorchExpertStore, ExpertCache
from residency.scheduler import ResidencyScheduler
from residency.execution import execute_routed


def identity(start=4, sequence=1, worker='reference', generation=1, request_id='req'):
    return dict(worker=worker, generation=generation, request_id=request_id,
                sequence=sequence, target_start=start, tokens=[20,21], positions=[start+1,start+2])


def routes():
    return np.tile(np.arange(24).reshape(1,3,8), (48,1,1)).tolist()


class OracleTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/'trace.jsonl'

    def record(self):
        trace=OracleTrace(self.path,'record');i=identity()
        self.assertIsNone(trace.begin(i,[19,20,21],[4,5,6]))
        for layer,row in enumerate(routes()):trace.layer(layer,row)
        trace.finish()
        return trace

    def test_frequency_first_position_and_id_ties(self):
        r=np.asarray(routes())
        r[:,1,:]=[7,6,5,4,3,2,1,0]
        r[:,2,:]=[20,21,22,23,24,25,26,7]
        scores=ranked_scores(r)
        self.assertEqual(scores.dtype,np.float32)
        self.assertEqual(scores.shape,(48,128))
        self.assertEqual(np.argsort(-scores[0])[:8].tolist(),[7,0,1,2,3,4,5,6])
        self.assertTrue(np.array_equal(scores,ranked_scores(r)))

    def test_multiple_position_union_k8_not_full_oracle(self):
        scores=ranked_scores(routes())
        self.assertEqual(np.argsort(-scores[0])[:8].tolist(),list(range(8)))
        self.assertEqual(len(set(sum(routes()[0],[]))),24)
        for bad in (np.zeros((48,2,8),int), np.full((48,3,8),128),np.zeros((48,3,8),int)):
            with self.assertRaises(ValueError):ranked_scores(bad)

    def test_roundtrip_identity_rebind_once_and_no_replay_io(self):
        self.record();replay=OracleTrace(self.path,'replay')
        live=identity(worker='new-worker',generation=43,request_id='external-new',sequence=99)
        with patch('pathlib.Path.open',side_effect=AssertionError('Replay disk IO')):
            scores=replay.begin(live,[19,20,21],[4,5,6])
            for layer,row in enumerate(routes()):replay.layer(layer,row)
            replay.finish()
        self.assertEqual(scores.shape,(48,128));self.assertEqual(replay.matches,1)
        with self.assertRaisesRegex(ValueError,'Reused|stale'):replay.begin(live,[19,20,21],[4,5,6])
        self.assertGreater(replay.lookup_ns,0)

    def test_missing_truncated_mismatched_and_divergence(self):
        self.record()
        for tokens,positions in (([19,20],[4,5]),([19,20,22],[4,5,6]),([19,20,21],[5,6,7]),([18,20,21],[4,5,6])):
            replay=OracleTrace(self.path,'replay')
            with self.assertRaises(ValueError):replay.begin(identity(),tokens,positions)
        replay=OracleTrace(self.path,'replay');replay.begin(identity(),[19,20,21],[4,5,6])
        with self.assertRaisesRegex(ValueError,'diverged'):replay.layer(0,[[99]*8]*3)
        replay.abort()
        with self.assertRaisesRegex(ValueError,'Missing'):replay.begin(identity(start=5,sequence=2),[19,20,21],[5,6,7])

    def test_reset_abort_and_partial_record_not_published(self):
        recorder=OracleTrace(self.path,'record');recorder.begin(identity(),[19,20,21],[4,5,6])
        recorder.layer(0,routes()[0])
        with self.assertRaises(ValueError):recorder.finish()
        recorder.abort();self.assertEqual(len(self.path.read_text().splitlines()),1)
        replay=OracleTrace(self.path,'replay')
        with self.assertRaises(ValueError):replay.begin(identity(),[19,20,21],[4,5,6])
        recorder.begin(identity(start=5,sequence=2),[19,20,21],[5,6,7])
        for layer,row in enumerate(routes()):recorder.layer(layer,row)
        recorder.finish();replay=OracleTrace(self.path,'replay')
        replay.begin(identity(start=5),[19,20,21],[5,6,7])
        with self.assertRaises(ValueError):replay.reset()
        replay.abort();replay.reset();replay.begin(identity(start=5,generation=2),[19,20,21],[5,6,7])
        self.assertIsNotNone(replay.active)

    def test_fake_batch_handoff_unsupported_steps_and_request_reuse(self):
        trace=OracleTrace(self.path,'record')
        first=identity()
        self.assertIsNone(begin_verified(trace,{},['req'],[19],[4],[0,1]))
        self.assertIsNone(trace.active)
        self.assertIsNone(begin_verified(trace,{'req':first},['req'],[19,20,21],[4,5,6],[0,3],unsupported=True))
        self.assertIsNone(trace.active)
        begin_verified(trace,{'req':first},['req'],[19,20,21],[4,5,6],[0,3])
        for layer,row in enumerate(routes()):trace.layer(layer,row)
        trace.finish()
        second=identity(generation=2,sequence=2)
        trace.begin(second,[19,20,21],[4,5,6])
        for layer,row in enumerate(routes()):trace.layer(layer,row)
        trace.finish()
        replay=OracleTrace(self.path,'replay')
        for generation,sequence in ((50,70),(51,71)):
            live=identity(worker='other',generation=generation,sequence=sequence)
            scores=begin_verified(replay,{'req':live},['req'],[19,20,21],[4,5,6],[0,3])
            self.assertEqual(scores.shape,(48,128))
            for layer,row in enumerate(routes()):replay.layer(layer,row)
            replay.finish()
        self.assertEqual(replay.cursor,2)
        self.assertEqual(len(replay.bindings),2)

    def test_reused_source_record_and_preload_bounds(self):
        self.record()
        text=self.path.read_text();self.path.write_text(text+text.splitlines()[1]+'\n')
        with self.assertRaisesRegex(ValueError,'Reused|stale'):OracleTrace(self.path,'replay')
        self.path.write_text(text)
        with patch('residency.oracle.MAX_BYTES',1):
            with self.assertRaisesRegex(ValueError,'bound'):OracleTrace(self.path,'replay')
        replay=OracleTrace(self.path,'replay')
        with patch('residency.oracle.MAX_PASSES',0):
            with self.assertRaisesRegex(ValueError,'capacity'):replay.begin(identity(),[19,20,21],[4,5,6])

    def test_actual_runner_source_replay_does_not_load_ridge(self):
        import ast
        from types import SimpleNamespace
        path=Path('runtime/vllm/vllm/v1/worker/gpu/model_runner.py')
        tree=ast.parse(path.read_text())
        method=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_proposal_tracker')
        namespace={}
        exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),'exec'),namespace)
        worker=SimpleNamespace(_residency_proposals=SimpleNamespace(),speculative_config=object(),vllm_config=object())
        provider=SimpleNamespace(enabled=lambda:True,validate_config=Mock())
        env={'VLLM_RESIDENCY_ORACLE_REPLAY':str(self.path),'VLLM_RESIDENCY_GUIDED':'1',
             'VLLM_RESIDENCY_PROPOSAL_IDENTITY':'1'}
        with patch.dict('os.environ',env,clear=True), patch.dict('sys.modules',{
                'vllm.model_executor.layers.fused_moe.cpu_backed':provider}), patch(
                'residency.observation.RidgeObserver.from_artifact',side_effect=AssertionError('Ridge loaded')):
            self.assertIs(namespace['_proposal_tracker'](worker),worker._residency_proposals)
            provider.validate_config.assert_called_once()

    def test_schema_and_bounds(self):
        self.path.write_text('{}\n')
        with self.assertRaises(ValueError):OracleTrace(self.path,'replay')
        with patch.dict('os.environ',{},clear=True):self.assertIsNone(configured_trace())
        with patch.dict('os.environ',{'VLLM_RESIDENCY_ORACLE_REPLAY':str(self.path)},clear=True):
            with self.assertRaises(ValueError):configured_trace()

    def test_real_scheduler_execution_admission_boundaries_and_wrong_selected_experts(self):
        self.record();replay=OracleTrace(self.path,'replay')
        scores=replay.begin(identity(worker='live'),[19,20,21],[4,5,6])
        weights={(l,e):(torch.tensor([float(e)]),) for l in range(48) for e in range(128)}
        def run(trace):
            store=TorchExpertStore(weights,256,device='cpu')
            scheduler=ResidencyScheduler(ExpertCache(store),predicted_per_layer=8,lookahead=4)
            scheduler.oracle_trace=trace
            begin=Mock(wraps=scheduler.begin_pass);scheduler.begin_pass=begin
            prepare=Mock(wraps=scheduler.prepare_layer);scheduler.prepare_layer=prepare
            finish=Mock(wraps=scheduler.finish_layer);scheduler.finish_layer=finish
            scheduler.begin_pass(scores)
            outputs=[]
            for layer,rows in enumerate(routes()):
                ids=torch.tensor(rows);routing=torch.full((3,8),1/8)
                def kernel(x,buffers,w,slots):return x+(buffers[0][slots,0]*w).sum(1,keepdim=True)
                outputs.append(execute_routed(scheduler,layer,torch.zeros(3,1),routing,ids,kernel))
            scheduler.end_pass()
            self.assertEqual(begin.call_count,1);self.assertEqual(prepare.call_count,48);self.assertEqual(finish.call_count,48)
            self.assertEqual(len(scheduler.selected),0)
            self.assertLessEqual(scheduler.cache.peak_occupancy,64)
            self.assertGreater(scheduler.metrics['mandatory_loads'],0)
            return outputs,scheduler.metrics
        reference,refmetrics=run(None);actual,metrics=run(replay);replay.finish()
        for a,b in zip(reference,actual):torch.testing.assert_close(a,b,rtol=0,atol=0)
        for key in ('advance_calls','speculative_loads','mandatory_loads','victim_selection_calls'):
            self.assertEqual(metrics[key],refmetrics[key])


if __name__=='__main__':unittest.main()
