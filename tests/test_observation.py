"""CPU observation contract/lifecycle tests; no scheduler is passed to observer."""
import importlib.util
import hashlib
from pathlib import Path
import unittest
import numpy as np
from residency.observation import RidgeObserver, ordered_features
import test_ridge_artifact as artifact_fixture

path=Path(__file__).resolve().parents[1]/'runtime/vllm/vllm/v1/worker/gpu/proposal_identity.py'
spec=importlib.util.spec_from_file_location('observation_tracker',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class ObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        artifact_fixture.ArtifactTests.setUpClass()
    @classmethod
    def tearDownClass(cls):
        artifact_fixture.ArtifactTests.tearDownClass()
    def observer(self):
        return RidgeObserver.from_artifact(artifact_fixture.ArtifactTests.path,
            hashlib.sha256(artifact_fixture.ArtifactTests.path.read_bytes()).hexdigest())
    def test_checksum_and_contract(self):
        with self.assertRaisesRegex(ValueError,'SHA-256'):
            RidgeObserver.from_artifact(artifact_fixture.ArtifactTests.path,'0'*64)
        observer=self.observer()
        self.assertEqual(observer.diagnostics()['artifact_load_count'],1)
        first=np.arange(2048,dtype=np.float32)/2047
        second=-first
        features=ordered_features([first,second])
        self.assertEqual(features.shape,(2,2048))
        self.assertTrue(np.any(features != features.astype(np.float16).astype(np.float32)))
        x=observer.predictor.preprocess(features)
        expected=artifact_fixture.ArtifactTests.scaler.transform(features.astype(np.float16).astype(np.float32).reshape(1,4096))
        np.testing.assert_array_equal(x,expected)
        self.assertEqual(x.dtype,np.float32)
        self.assertTrue(x.flags.c_contiguous)
        np.testing.assert_allclose(observer.predictor.predict(features),
            artifact_fixture.ArtifactTests.ridge.predict(expected).reshape(48,128),rtol=1e-6,atol=1e-6)
        for invalid in ([first], [first,first,first], [first[:2],second[:2]]):
            with self.assertRaises(ValueError):ordered_features(invalid)
    def test_rejects_schema_even_with_matching_checksum(self):
        import json
        import tempfile
        with np.load(artifact_fixture.ArtifactTests.path,allow_pickle=False) as data:
            arrays={name:data[name] for name in data.files}
        metadata=json.loads(str(arrays['metadata_json']))
        metadata['output_order']='expert,layer'
        arrays['metadata_json']=json.dumps(metadata)
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'bad.npz'
            np.savez_compressed(target,**arrays)
            digest=hashlib.sha256(target.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError,'Invalid draft Ridge artifact'):
                RidgeObserver.from_artifact(target,digest)

    def test_once_matching_and_stale_cleanup(self):
        observer=self.observer(); tracker=module.ProposalTracker();tracker.observer=observer
        tracker.start('a');identity=tracker.publish('a',10,[31,32])
        observer.publish(identity,np.zeros((2,2048),dtype=np.float32),copy_ns=123)
        tracker.begin_step({'a':identity})
        self.assertEqual(tracker.verify('a',[9,31,32],[10,11,12]),identity)
        self.assertEqual(observer.stats['matching_verifications'],1)
        self.assertIsNone(observer.consume(identity))
        self.assertEqual(observer.stats['matching_verifications'],1)
        identity=tracker.publish('a',13,[33,34]);observer.publish(identity,np.zeros((2,2048)))
        tracker.begin_step({})
        self.assertIsNone(observer.mailbox.pending)
        self.assertEqual(observer.stats['predictions'],2)
    def test_mismatch_cancellation_reuse_and_error(self):
        observer=self.observer();tracker=module.ProposalTracker();tracker.observer=observer
        tracker.start('a')
        for mode in ('mismatch','cancel','error'):
            identity=tracker.publish('a',10,[31,32]);observer.publish(identity,np.zeros((2,2048)))
            tracker.begin_step({'a':identity})
            if mode=='mismatch':tracker.verify('a',[9,31],[10,11])
            elif mode=='cancel':tracker.remove('a');tracker.start('a')
            else:
                class Worker:
                    _residency_proposals=tracker
                    @module.clear_identity_on_error
                    def fail(self):raise RuntimeError('failure')
                with self.assertRaises(RuntimeError):Worker().fail()
            self.assertIsNone(observer.mailbox.pending)
        self.assertEqual(observer.stats['matching_verifications'],0)
    def test_invalid_features_and_missing_identity(self):
        observer=self.observer()
        observer.publish(None,np.zeros((2,2048)))
        self.assertEqual(observer.stats['predictions'],0)
        observer.publish({'request_id':'a'},np.zeros((1,2048)))
        self.assertEqual(observer.rejected['invalid_features'],1)
        self.assertIsNone(observer.mailbox.pending)
