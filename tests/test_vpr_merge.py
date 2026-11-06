"""CPU-only merge integrity tests. No training/evaluation/inference entrypoints."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from dataset_utils import (VPR_MERGED_WORKLOAD_SHA256, dataset_rows, frozen_rows,
                           metadata_subset)
from merge_vpr_dataset import (VERSION_HASH, check_arrays, check_identities,
                               compatible, workload_bytes)


class MergeTests(unittest.TestCase):
    def block(self):
        routing = np.broadcast_to(np.arange(8, dtype=np.uint8), (2, 3, 48, 8)).copy()
        labels = np.zeros((2, 48, 128), np.uint8)
        labels[:, :, :8] = 1
        return dict(X=np.zeros((2, 2, 2048), np.float16), Y=labels, routing=routing)

    def test_independent_union_validation_and_corruption(self):
        check_arrays(self.block())
        for key in ('features', 'labels', 'experts', 'dtype', 'shape'):
            block = self.block()
            if key == 'features': block['X'][0, 0, 0] = np.inf
            if key == 'labels': block['Y'][0, 0, 100] = 1
            if key == 'experts': block['routing'][0, 0, 0, 0] = 128
            if key == 'dtype': block['X'] = block['X'].astype(np.float32)
            if key == 'shape': block['routing'] = block['routing'][:, :2]
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_arrays(block)

    def test_proposal_union_uses_all_three_positions(self):
        block = self.block()
        block['routing'][0, 2, 0, 0] = 100
        with self.assertRaisesRegex(ValueError, 'union'):
            check_arrays(block)
        block['Y'][0, 0, 100] = 1
        check_arrays(block)

    def test_duplicate_prompt_and_source_identities_rejected(self):
        rows = frozen_rows()[:2]
        check_identities(rows)
        for key in ('id', 'prompt', 'source'):
            altered = copy.deepcopy(rows)
            altered[1][key] = altered[0][key]
            if key == 'source': altered[1]['source_id'] = altered[0]['source_id']
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'Duplicate'):
                check_identities(altered)

    def test_unregistered_hash_and_forged_rows_refused(self):
        with self.assertRaisesRegex(ValueError, 'frozen workload hash'):
            dataset_rows({'workload_sha256': 'arbitrary', 'workload_rows_json': '[]'})
        with self.assertRaisesRegex(ValueError, 'rows/hash'):
            dataset_rows({'workload_sha256': VPR_MERGED_WORKLOAD_SHA256,
                          'workload_rows_json': '{}\n'})
        self.assertEqual(VERSION_HASH, VPR_MERGED_WORKLOAD_SHA256)

    def test_versioned_rows_preserve_parent_and_training_only(self):
        original = frozen_rows()
        extra = {**original[0], 'id': 'new', 'split': 'train'}
        rows = original + [extra]
        data = {'workload_sha256': hashlib.sha256(workload_bytes(rows)).hexdigest(),
                'workload_rows_json': workload_bytes(rows).decode()}
        # Patch only the allowlisted digest to exercise a tiny synthetic version.
        with patch('dataset_utils.VPR_MERGED_WORKLOAD_SHA256', data['workload_sha256']):
            self.assertEqual(dataset_rows(data), rows)
        for changed in ([{**original[0], 'split': 'test'}] + original[1:] + [extra],
                        original + [{**extra, 'split': 'validation'}]):
            data['workload_rows_json'] = workload_bytes(changed).decode()
            data['workload_sha256'] = hashlib.sha256(workload_bytes(changed)).hexdigest()
            with patch('dataset_utils.VPR_MERGED_WORKLOAD_SHA256', data['workload_sha256']), \
                 self.assertRaisesRegex(ValueError, 'preserve original'):
                dataset_rows(data)

    def test_versioned_workload_metadata_survives_subset(self):
        from dataset_utils import ROW_METADATA
        data = {key: np.asarray(['a', 'b']) for key in ROW_METADATA}
        data.update(workload_sha256=np.asarray(VERSION_HASH), workload_rows_json=np.asarray('sealed rows'))
        result = metadata_subset(data, np.asarray([True, False]))
        self.assertEqual(str(result['workload_rows_json']), 'sealed rows')
        self.assertEqual(result['prompt_ids'].tolist(), ['a'])

    def test_original_metadata_only_callers_remain_compatible(self):
        import warnings
        from dataset_utils import ROW_METADATA, validate_metadata
        from test_dataset_pipeline import fixture
        data = fixture()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            validate_metadata({key: data[key] for key in ROW_METADATA})

    def test_environment_and_hook_changes_not_silently_ignored(self):
        old = {'models': {}, 'settings': {}, 'software': {}, 'instrumentation': {},
               'environment': {}, 'code_sha256': {k: 'same' for k in
               ['build_dataset_v2.py', 'patches/speculator.patch', 'patches/worker.patch',
                'prompts/validate_workload.py', 'collect_workload.py', 'collection_safety.py']}}
        new = copy.deepcopy(old)
        new['environment'] = {'OMP_NUM_THREADS': '4'}
        with patch('merge_vpr_dataset.collector.sha256', return_value='same'):
            compatible(old, new)
            new['environment']['VLLM_OTHER'] = '1'
            with self.assertRaisesRegex(ValueError, 'environment'):
                compatible(old, new)
            new['environment'] = {'OMP_NUM_THREADS': '4'}
            new['instrumentation'] = {'draft': 'changed'}
            with self.assertRaisesRegex(ValueError, 'instrumentation'):
                compatible(old, new)

    def test_alignment_refuses_duplicate_positions_and_wrong_candidates(self):
        from build_dataset_v2 import align_attempt
        from test_collector import write_traces
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_traces(root, 'request', [11, 12, 13, 14])
            aligned, _ = align_attempt(root)
            self.assertEqual(len(aligned['X']), 1)
            path = next((root / 'draft_traces').glob('*.npz'))
            with np.load(path, allow_pickle=False) as source:
                values = {k: source[k] for k in source.files}
            duplicate = path.with_name('draft_' + 'f' * 32 + '.npz')
            np.savez_compressed(duplicate, **values)
            with self.assertRaisesRegex(ValueError, 'Duplicate key'):
                align_attempt(root)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_traces(root, 'request', [11, 12, 13, 14])
            for path in (root / 'draft_traces').glob('*.npz'):
                with np.load(path, allow_pickle=False) as source:
                    values = {k: source[k] for k in source.files}
                if int(values['token_starts'][0]) == 0:
                    values['draft_tokens'][0, 0] = 999
                    np.savez_compressed(path, **values)
            with self.assertRaisesRegex(ValueError, 'Token mismatch'):
                align_attempt(root)


if __name__ == '__main__':
    unittest.main()
