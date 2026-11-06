"""Focused validation suite; excludes all training and evaluation entrypoints."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]

names = ['test_vpr_merge', 'test_workload', 'test_collector', 'test_collection_safety']
names += ['test_dataset_pipeline.DatasetTests.' + name for name in [
    'test_frozen_splits_ignore_request_sort_order',
    'test_metadata_and_order_corruption_rejected',
    'test_known_related_family_cross_split_is_rejected',
    'test_unresolved_families_cannot_pass_strict_mode',
    'test_history_never_crosses_requests_or_missing_passes',
    'test_alignment_preserves_gap_when_partial_verification_is_excluded',
    'test_history_leakage_is_detected_on_load',
    'test_old_unlabelled_dataset_and_overwrite_refused',
    'test_combiner_uses_valid_retry_and_refuses_ambiguous_successes']]
names.append('test_dataset_pipeline.PilotRegressionTests')
result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(names))
raise SystemExit(not result.wasSuccessful())
