"""CPU compatibility, scheduler consumption, and 8-slot Belady gates."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from residency.artifact import RidgeArtifact,MLPArtifact
from residency.belady import validate_live_configuration,FutureAccessIndex
from residency.cache import TorchExpertStore,ExpertCache
from residency.scheduler import ResidencyScheduler
from residency.observation import RidgeObserver
from residency.system_benchmark import HEADS,prepare


class SystemTests(unittest.TestCase):
    def test_eight_slot_future_index_skips_already_executed_token_groups(self):
        from residency.oracle import OracleTrace
        from residency.execution import execute_routed
        routes=[list(range(8)),list(range(4,12)),list(range(8,16))]
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'trace.jsonl';writer=OracleTrace(path,'record')
            for seq,start in [(1,4),(2,6)]:
                identity=dict(worker='cpu',generation=1,request_id='req',sequence=seq,
                              target_start=start,tokens=[20,21],positions=[start+1,start+2])
                writer.begin(identity,[19,20,21],[start,start+1,start+2])
                for layer in range(48):writer.layer(layer,routes)
                writer.finish()
            with patch.dict('os.environ',{'VLLM_RESIDENCY_EVICTION_POLICY':'belady','VLLM_CPU_EXPERT_CACHE_SLOTS':'8'}):
                trace=OracleTrace(path,'replay')
            index=trace.future_index
            self.assertEqual(index.epochs,288)
            self.assertEqual(index.epoch_for(0,0,1),1)
            self.assertEqual(index.next_use((0,0),1),144)
            self.assertEqual(index.next_use((0,4),1),1)
            self.assertEqual(index.epoch_for(1,0,0),144)
            weights={(l,e):(torch.tensor([float(l*128+e)]),) for l in range(48) for e in range(128)}
            cache=ExpertCache(TorchExpertStore(weights,32,device='cpu'))
            scheduler=ResidencyScheduler(cache,eviction_policy='belady');scheduler.oracle_trace=trace
            identity=dict(worker='new',generation=2,request_id='live',sequence=10,
                          target_start=4,tokens=[20,21],positions=[5,6])
            scores=trace.begin(identity,[19,20,21],[4,5,6]);scheduler.begin_pass(scores)
            observed=[]
            original=scheduler._victim
            def checked(*,mandatory):
                observed.append(index.epoch_for(trace.cursor,scheduler.current,scheduler.belady_group_index))
                return original(mandatory=mandatory)
            scheduler._victim=checked
            for layer in range(48):
                def kernel(x,buffers,weights,ids):return x+(buffers[0][ids,0]*weights).sum(1,keepdim=True)
                out=execute_routed(scheduler,layer,torch.zeros(3,1),torch.ones(3,8)/8,torch.tensor(routes),kernel)
                torch.testing.assert_close(out,torch.tensor([[layer*128+3.5],[layer*128+7.5],[layer*128+11.5]]),rtol=0,atol=0)
            trace.finish();scheduler.end_pass()
            self.assertTrue({0,1,2,3,143}<=set(observed))
            self.assertEqual(cache.peak_occupancy,8)

    def test_complete_8_slot_belady_replay_matches_default_execution(self):
        from test_belady import BeladyTests
        capacities=[]
        def eight_slot_store(weights,budget,**kwargs):
            store=TorchExpertStore(weights,32,**kwargs)
            capacities.append(store.capacity)
            return store
        with patch('test_belady.TorchExpertStore',side_effect=eight_slot_store):
            BeladyTests().test_complete_cpu_oracle_passes_preserve_execution_and_opportunities()
        self.assertEqual(capacities,[8,8])

    def test_real_checkpoints_match_training_predictors(self):
        from prediction.scaling import predictor_from_checkpoint,preprocess
        raw=np.random.default_rng(2430).normal(size=(2,2048)).astype(np.float32)
        for name in ('new_ridge','new_mlp'):
            path=HEADS[name];actual=(MLPArtifact if name=='new_mlp' else RidgeArtifact)(path)
            fn,scaler=predictor_from_checkpoint(path)
            np.testing.assert_array_equal(actual.preprocess(raw),preprocess(raw.astype(np.float16),scaler))
            np.testing.assert_allclose(actual.predict(raw),fn(preprocess(raw.astype(np.float16),scaler)).reshape(48,128),rtol=1e-5,atol=1e-6)
        RidgeArtifact(HEADS['old_ridge'])

    def test_mlp_rejects_checksum_shapes_and_nonfinite_features(self):
        with self.assertRaisesRegex(ValueError,'checksum|SHA'):MLPArtifact(HEADS['new_mlp'],expected_sha256='bad')
        artifact=MLPArtifact(HEADS['new_mlp'])
        for raw in [np.zeros((4096,)),np.full((2,2048),np.inf),np.full((2,2048),1e10)]:
            with self.assertRaises(ValueError):artifact.predict(raw)
        with np.load(HEADS['new_mlp']) as d:values={k:d[k] for k in d.files}
        values['w1']=values['w1'][:255]
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'bad.npz';np.savez(path,**values)
            with self.assertRaisesRegex(ValueError,'Invalid draft MLP'):MLPArtifact(path)

    def test_training_ties_and_mailbox_reach_scheduler(self):
        weights={(0,e):(torch.tensor([float(e)]),) for e in range(10)}
        store=TorchExpertStore(weights,32,device='cpu');cache=ExpertCache(store)
        scheduler=ResidencyScheduler(cache,layers=1,experts=10,predicted_per_layer=8,lookahead=1)
        # Add resident high IDs; explicit benchmark ties must still choose 0..7.
        cache.admit((0,9),kind='mandatory')
        scheduler.score_tie_rule='expert_id';scheduler.begin_pass(np.ones((1,10)))
        self.assertEqual(scheduler.selected,{(0,e) for e in range(8)})
        self.assertGreater(scheduler.metrics['speculative_loads'],0)
        scheduler.abort_pass()
        observer=RidgeObserver(MLPArtifact(HEADS['new_mlp']))
        identity={'request_id':'cpu-test','sequence':1}
        observer.publish(identity,np.zeros((2,2048),np.float32))
        scores=observer.consume(identity)
        self.assertEqual(scores.shape,(48,128));self.assertEqual(observer.stats['matching_verifications'],1)

    def test_belady_8_and_64_preserve_legal_victims(self):
        rng=np.random.default_rng(52)
        for capacity in (8,64):
            validate_live_configuration(capacity,48,8)
            keys=[(0,i) for i in range(capacity+16)]
            future=FutureAccessIndex([set(rng.choice(len(keys),8,replace=False).tolist()) for _ in range(6)])
            # Separate arbitrary keys exercise deterministic distance/LRU ties.
            index=FutureAccessIndex([{key for key in keys[:8]},set(keys[-8:]),set(keys[8:16])])
            resident=set(keys[:capacity]);locked=set(keys[:2]);protected=set(keys[2:4]);recency={key:i for i,key in enumerate(keys)}
            for mandatory in (False,True):
                legal=resident-locked-(set() if mandatory else protected)
                victim=index.victim(legal,0,recency)
                self.assertIn(victim,legal)
                self.assertEqual(index.next_use(victim,0),max(index.next_use(k,0) for k in legal))
        for c in (1,16,32):
            with self.assertRaises(ValueError):validate_live_configuration(c,48,8)

    def test_manifest_disjoint_fixed_workload(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)/'plan';prepare(root);m=json.loads((root/'manifest.json').read_text())
            self.assertEqual(len(m['prompts']),10);self.assertEqual(m['repeats'],3)
            self.assertEqual(m['slots'],[64,8]);self.assertFalse(m['execution_tracing'])
            self.assertGreater(max(p['input_tokens'] for p in m['prompts']),min(p['input_tokens'] for p in m['prompts']))


if __name__=='__main__':unittest.main()
