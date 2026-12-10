import unittest
import numpy as np
from scripts.analyze_live_predictors import paired


class PairedLiveAnalysisTests(unittest.TestCase):
    def test_whole_prompt_bootstrap_preserves_known_ratio_across_repetitions(self):
        a=[];b=[]
        for prompt in range(10):
            for repeat in range(3):
                value=100+prompt*20+repeat*3
                a.append(dict(prompt_id=str(prompt),repeat=repeat,
                    timing=dict(amortized_decode_ms_per_token_after_first=value*1.1)))
                b.append(dict(prompt_id=str(prompt),repeat=repeat,
                    timing=dict(amortized_decode_ms_per_token_after_first=value)))
        result=paired(a,b)
        self.assertEqual(result['n_pairs'],30)
        self.assertEqual(result['prompts'],10)
        self.assertAlmostEqual(result['change_pct'],10.)
        np.testing.assert_allclose(result['ci95_pct'],[10.,10.])
        np.testing.assert_allclose(paired(a,a)['ci95_pct'],[0.,0.])

    def test_pairing_uses_prompt_and_repeat(self):
        def row(p,r,t):return dict(prompt_id=p,repeat=r,timing=dict(amortized_decode_ms_per_token_after_first=t))
        a=[row('x',0,110),row('y',0,220)]
        b=[row('y',0,200),row('x',0,100),row('x',1,5000)]
        result=paired(a,b)
        self.assertAlmostEqual(result['change_pct'],10.)
        self.assertEqual(result['n_pairs'],2)


if __name__=='__main__':unittest.main()
