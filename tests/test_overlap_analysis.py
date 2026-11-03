import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

class OverlapAnalysisTests(unittest.TestCase):
    def test_activity_intersections_and_correlations(self):
        spec=importlib.util.spec_from_file_location('overlap',Path(__file__).resolve().parents[1]/'scripts/analyze_async_overlap.py')
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        self.assertEqual(mod.overlap_duration((0,10),[(1,5),(3,8)]),7)
        events=[dict(ph='X',cat='user_annotation',name='vpr.load1.speculative.projection1.copy',ts=0,dur=10,tid=1),
                dict(ph='X',cat='cuda_runtime',name='cudaMemcpyAsync',ts=2,dur=2,tid=1,args={'correlation':1}),
                dict(ph='X',cat='user_annotation',name='vpr.MoE.layer1',ts=20,dur=10,tid=1),
                dict(ph='X',cat='cuda_runtime',name='cudaLaunchKernel',ts=21,dur=2,tid=1,args={'correlation':2}),
                dict(ph='X',cat='gpu_memcpy',name='HtoD',ts=40,dur=10,tid=3,args={'correlation':1,'stream':3}),
                dict(ph='X',cat='kernel',name='moe',ts=45,dur=10,tid=7,args={'correlation':2,'stream':7})]
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/'trace.json';p.write_text(json.dumps({'traceEvents':events}))
            result=mod.analyze(p)
        self.assertTrue(result['activity_overlap_verified'])
        self.assertEqual(result['origins']['speculative']['dma_overlap_with_MoE_us'],5)
