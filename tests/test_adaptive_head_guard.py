import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))
from capacity_experiment import check_adaptive_head


class AdaptiveHeadGuardTests(unittest.TestCase):
    def test_matching_heads_pass(self):
        check_adaptive_head('residual', 'new_resid', True)
        check_adaptive_head('ridge', 'new_ridge', True)
        check_adaptive_head('ridge', 'new_mlp', True)

    def test_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            check_adaptive_head('ridge', 'new_resid', True)
        with self.assertRaises(ValueError):
            check_adaptive_head('residual', 'new_ridge', True)

    def test_mixed_files_and_headless_modes_are_allowed(self):
        check_adaptive_head('mixed', 'new_resid', True)
        check_adaptive_head('mixed', 'new_ridge', True)
        check_adaptive_head('residual', 'oracle', True)
        check_adaptive_head('residual', 'demand', False)


if __name__ == '__main__':
    unittest.main()
