"""Synthetic CPU-only correctness gates for scaling study."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from prediction.scaling import (Metrics, RidgePath, alpha_search, occurrence_counts,
                               predictor_from_checkpoint, preprocess, ridge_statistics,
                               score_key, subset_ids, topk)
from residency.oracle import ranked_scores


class ScalingTests(unittest.TestCase):
    def test_peak_memory_excludes_inherited_preexec_high_water(self):
        # Hold an allocation across exec so getrusage inherits a larger RSS;
        # the measurement must use this executable's Linux VmHWM instead.
        allocation=np.ones(64_000_000,np.float32)
        code=('import json,resource; from prediction.scaling import peak_rss_bytes; '
              'print(json.dumps([peak_rss_bytes(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024]))')
        actual,inherited=json.loads(subprocess.check_output([sys.executable,'-c',code],text=True))
        self.assertGreater(actual,0)
        self.assertLess(actual,inherited)
        self.assertEqual(allocation[0],1)

    def test_score_ties_lower_expert_id(self):
        scores=np.ones((2,48,128),np.float32)
        np.testing.assert_array_equal(topk(scores,8),np.broadcast_to(np.arange(8),(2,48,8)))
        with self.assertRaises(ValueError): topk(np.full((48,128),np.nan),8)

    def test_micro_recall_and_occurrences_distinct(self):
        routing=np.broadcast_to(np.arange(8,dtype=np.uint8),(1,3,48,8)).copy()
        routing[:,2,:,-1]=8
        counts,_=occurrence_counts(routing);labels=(counts>0).astype(np.uint8)
        scores=np.zeros((1,48,128),np.float32)
        m=Metrics();m.add(scores,labels,routing);r=m.result()
        self.assertAlmostEqual(r['recall8'],8/9)
        self.assertAlmostEqual(r['recall16'],1)
        self.assertAlmostEqual(r['occurrence8'],23/24)
        self.assertAlmostEqual(r['oracle_occurrence8'],23/24)
        self.assertEqual(len(r['layers']),48);self.assertEqual(len(r['quartiles']),4)

    def test_oracle_existing_tie_rule(self):
        rng=np.random.default_rng(17)
        routing=np.asarray([[rng.choice(128,8,replace=False) for _ in range(48)] for _ in range(3)],np.uint8)[None]
        counts,first=occurrence_counts(routing)
        ids=np.lexsort((np.broadcast_to(np.arange(128),counts.shape),first,-counts.astype(np.int16)),axis=-1)[0,:,:8]
        expected=topk(ranked_scores(routing[0].transpose(1,0,2)),8)
        np.testing.assert_array_equal(ids,expected)

    def test_bad_routing_or_labels_refused(self):
        routing=np.broadcast_to(np.arange(8,dtype=np.uint8),(1,3,48,8)).copy()
        labels=np.ones((1,48,128),np.uint8)
        with self.assertRaisesRegex(ValueError,'Union'): Metrics().add(np.zeros(labels.shape),labels,routing)
        routing[0,0,0,0]=1
        with self.assertRaisesRegex(ValueError,'Duplicate'): occurrence_counts(routing)

    def test_ridge_path_matches_sklearn_cholesky_and_alpha_scaling(self):
        rng=np.random.default_rng(11)
        raw=rng.normal(size=(91,17)).astype(np.float32)
        x=StandardScaler().fit_transform(raw); y=rng.integers(0,2,(91,23)).astype(np.uint8)
        val=rng.normal(size=(19,17)).astype(np.float32)
        with threadpool_limits(limits=1):
            gram,cross,xmean,ymean=ridge_statistics(x,y)
            path=RidgePath(gram,cross,xmean,ymean,val)
            for alpha in [1.,10000.,1e6]:
                ref=Ridge(alpha=alpha,solver='cholesky').fit(x,y.astype(np.float32))
                np.testing.assert_allclose(path.scores(alpha),ref.predict(val),rtol=2e-5,atol=2e-6)
                coef,bias=path.coefficients(alpha)
                np.testing.assert_allclose(val@coef.T+bias,ref.predict(val),rtol=2e-5,atol=2e-6)

    def test_alpha_search_expands_once_refines_and_deduplicates(self):
        seen=[]
        def metric(a):
            seen.append(a);return dict(recall8=-abs(np.log10(a)+1),occurrence8=0.)
        best,tested=alpha_search(metric)
        self.assertEqual(best,.1);self.assertEqual(len(seen),len(set(seen)))
        self.assertIn(10000.,tested);self.assertIn(1e6,tested)
        self.assertNotIn(.01,tested)
        self.assertTrue(any(.1<a<1 for a in tested))

    def test_alpha_tie_uses_occurrence(self):
        best,_=alpha_search(lambda a:dict(recall8=.5,occurrence8=-abs(np.log10(a)-3)))
        self.assertEqual(best,1000.)

    def test_nested_subsets_preserve_original(self):
        original=[f'old{i}' for i in range(350)];all_ids=original+[f'new{i}' for i in range(1113)]
        subsets=subset_ids(original,all_ids)
        self.assertEqual(subsets,subset_ids(original,list(reversed(all_ids))))
        before=set()
        for size,ids in subsets.items():
            self.assertEqual(len(ids),size);self.assertTrue(before<=set(ids));self.assertTrue(set(original)<=set(ids));before=set(ids)
        self.assertEqual(set(subsets[350]),set(original))

    def test_numpy_mlp_checkpoint_matches_torch_and_preprocessing(self):
        import torch
        torch.manual_seed(2430);torch.set_num_threads(1)
        model=torch.nn.Sequential(torch.nn.Linear(4096,256),torch.nn.ReLU(),torch.nn.Linear(256,6144))
        rng=np.random.default_rng(13);raw=rng.normal(size=(3,2,2048)).astype(np.float16)
        scaler=StandardScaler().fit(rng.normal(size=(11,4096)).astype(np.float32))
        arrays={key:model.state_dict()[name].numpy() for key,name in [('w1','0.weight'),('b1','0.bias'),('w2','2.weight'),('b2','2.bias')]}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'model.npz';np.savez(path,**arrays,mean=scaler.mean_,scale=scaler.scale_,var=scaler.var_)
            fn,loaded=predictor_from_checkpoint(path);x=preprocess(raw,loaded)
            np.testing.assert_array_equal(x,scaler.transform(raw.astype(np.float32).reshape(3,4096)))
            with torch.inference_mode(): expected=model(torch.from_numpy(x)).numpy()
            np.testing.assert_allclose(fn(x),expected,rtol=1e-4,atol=1e-6)


if __name__=='__main__': unittest.main()
