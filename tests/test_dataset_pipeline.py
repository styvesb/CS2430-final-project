"""CPU-only metadata, alignment, history, and offline-script regression checks."""

import copy
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from build_dataset_v2 import align_attempt, combine_collections
from build_history import add_history
from dataset_utils import (WORKLOAD, frozen_rows, history_links, load_dataset,
                           request_segments, save_npz, split_masks, validate_metadata)

PILOT = ROOT / 'experiments/pilot_v2_3prompts_fix2'


def fixture():
    rows = {r['id']: r for r in frozen_rows()}
    ids = ['mbpp_000005', 'custom_long_021', 'gsm8k_000205']
    data = {key: [] for key in ['prompt_ids', 'splits', 'categories', 'topic_families', 'family_kinds',
                               'run_ids', 'attempt_ids', 'request_ids', 'pass_indices',
                               'draft_positions', 'target_positions']}
    for index, prompt_id in enumerate(ids):
        row = rows[prompt_id]
        for step in range(2):
            values = {'prompt_ids': prompt_id, 'splits': row['split'], 'categories': row['category'],
                      'topic_families': row['topic_family'], 'family_kinds': row['family_kind'],
                      'run_ids': 'run', 'attempt_ids': f'attempt-{index}',
                      'request_ids': ['z-train', 'a-validation', 'b-test'][index],
                      'pass_indices': step, 'draft_positions': step * 10,
                      'target_positions': step * 10 + 1}
            for key, value in values.items():
                data[key].append(value)
    data = {k: np.asarray(v) for k, v in data.items()}
    data['X'] = np.repeat(np.asarray([1., 10., 100.], dtype=np.float16), 2)[:, None, None] * np.ones((6, 2, 2048), np.float16)
    data['routing'] = np.empty((6, 3, 48, 8), np.uint8)
    data['Y'] = np.zeros((6, 48, 128), np.uint8)
    for i in range(6):
        experts = np.arange(8) + (i // 2) * 8
        data['routing'][i] = experts
        data['Y'][i, :, experts] = 1
    data['workload_sha256'] = np.asarray(hashlib.sha256(WORKLOAD.read_bytes()).hexdigest())
    data['schema_version'] = np.asarray(3)
    return data


class DatasetTests(unittest.TestCase):
    def test_frozen_splits_ignore_request_sort_order(self):
        data = fixture()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            validate_metadata(data)
        train, validation = split_masks(data)
        self.assertEqual(np.flatnonzero(train).tolist(), [0, 1])
        self.assertEqual(np.flatnonzero(validation).tolist(), [2, 3])
        self.assertEqual(np.flatnonzero(split_masks(data, 'test')[1]).tolist(), [4, 5])

    def test_metadata_and_order_corruption_rejected(self):
        for key, value in [('splits', 'test'), ('request_ids', ''), ('pass_indices', 1),
                           ('topic_families', 'fake'), ('attempt_ids', 'other-attempt')]:
            data = fixture()
            data[key][0] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_metadata(data)
        data = fixture()
        data['request_ids'][2:4] = data['request_ids'][0]
        with self.assertRaisesRegex(ValueError, 'multiple prompts'):
            validate_metadata(data)

    def test_known_related_family_cross_split_is_rejected(self):
        data = fixture()
        rows = copy.deepcopy(frozen_rows())
        for row in rows:
            if row['id'] in ['mbpp_000005', 'custom_long_021']:
                row['topic_family'] = 'shared-semantic-family'
                row['family_kind'] = 'topic'
        data['topic_families'] = data['topic_families'].astype('U64')
        data['family_kinds'] = data['family_kinds'].astype('U16')
        data['topic_families'][:4] = 'shared-semantic-family'
        data['family_kinds'][:4] = 'topic'
        with self.assertRaisesRegex(ValueError, 'Related-family leakage'):
            validate_metadata(data, rows)

    def test_unresolved_families_cannot_pass_strict_mode(self):
        with self.assertRaisesRegex(ValueError, 'Unresolved family'):
            validate_metadata(fixture(), strict_families=True)

    def test_history_never_crosses_requests_or_missing_passes(self):
        data = fixture()
        data['pass_indices'][3] = 2
        result = add_history(data)
        self.assertEqual(result['history_available'].tolist(), [False, True, False, False, False, True])
        self.assertEqual(result['history_gap'].tolist(), [False, False, False, True, False, False])
        for i in [0, 2, 3, 4]:
            self.assertFalse(result['history'][i].any())
        np.testing.assert_array_equal(result['history'][1], data['Y'][0])
        np.testing.assert_array_equal(result['history'][5], data['Y'][4])
        segments = list(request_segments(result, np.ones(6, bool)))
        self.assertEqual([s.tolist() for s in segments], [[0, 1], [2], [3], [4, 5]])
        data['pass_indices'][0:2] = [3, 4]
        links, gaps = history_links(data)
        self.assertTrue(gaps[0])
        self.assertEqual(links[0], -1)
        self.assertEqual(links[1], 0)

    def test_alignment_preserves_gap_when_partial_verification_is_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sub in ['draft_traces', 'raw_routing']:
                (root / sub).mkdir()
            executions = [(0, [11, 12, 13, 14], [21, 22]), (4, [20, 21, 22], [31, 32]),
                          (6, [30, 31], [41, 42]), (8, [40, 41, 42], [51, 52])]
            for i, (position, tokens, proposal) in enumerate(executions):
                name = f'{i:032x}.npz'
                np.savez_compressed(root / 'draft_traces' / ('draft_' + name),
                                    request_ids=['z-train'], token_starts=[position],
                                    features=np.full((1, 2, 2048), i, np.float32), draft_tokens=[proposal])
                np.savez_compressed(root / 'raw_routing' / ('step_' + name),
                                    request_ids=['z-train'], token_starts=[position], input_ids=tokens,
                                    routing=np.broadcast_to(np.arange(8), (len(tokens), 48, 8)))
            arrays, report = align_attempt(root)
            self.assertEqual(arrays['pass_indices'].tolist(), [0, 2])
            self.assertEqual(report['skipped'], {'terminal': 1, 'partial': 1})
            data = {k: v[:2] if v.ndim else v for k, v in fixture().items()}
            data.update(arrays)
            history = add_history(data)
            self.assertEqual(history['history_available'].tolist(), [False, False])
            self.assertEqual(history['history_gap'].tolist(), [False, True])
            self.assertFalse(history['history'].any())

    def test_cache_is_cold_after_gap(self):
        data = fixture()
        data['pass_indices'][3] = 2
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'gapped.npz'
            save_npz(path, **data)
            result = subprocess.run([sys.executable, '-B', str(ROOT / 'evaluate_lru_test.py'),
                                     '--dataset', str(path)], capture_output=True, text=True, cwd=ROOT)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.count('LRU recall = 0.00%'), 4)

    def test_history_leakage_is_detected_on_load(self):
        data = add_history(fixture())
        data['history'][2] = data['Y'][1]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'history.npz'
            save_npz(path, **data)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                with self.assertRaisesRegex(ValueError, 'History leaks'):
                    load_dataset(path)

    def test_predictions_propagate_metadata_and_fit_only_training(self):
        data = add_history(fixture())
        fitted = []
        class Scaler:
            def fit_transform(self, x):
                self.n = len(x)
                if self.n != 2:
                    raise AssertionError('Scaler fitted outside train split')
                return x
            def transform(self, x):
                return x
        class Ridge:
            def __init__(self, **kwargs):
                pass
            def fit(self, x, y):
                np.testing.assert_array_equal(y, data['Y'][:2].reshape(2, -1))
                fitted.append(x.copy())
            def predict(self, x):
                return np.zeros((len(x), 6144), np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / 'data.npz', Path(tmp) / 'predictions.npz'
            save_npz(source, **data)
            for script in ['train_linear.py', 'compare_predictors.py', 'save_predictions.py']:
                argv = [script, '--dataset', str(source)]  # Default must be validation.
                if script == 'save_predictions.py':
                    argv += ['--output', str(output)]
                with patch('sklearn.linear_model.Ridge', Ridge), patch('sklearn.preprocessing.StandardScaler', Scaler), \
                     patch.object(sys, 'argv', argv), warnings.catch_warnings(), redirect_stdout(io.StringIO()):
                    warnings.simplefilter('ignore')
                    runpy.run_path(str(ROOT / script), run_name='__main__')
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                predictions = load_dataset(output)
            for key in ['prompt_ids', 'splits', 'request_ids', 'run_ids', 'attempt_ids', 'pass_indices',
                        'draft_positions', 'target_positions']:
                np.testing.assert_array_equal(predictions[key], data[key][2:4])
            np.testing.assert_array_equal(predictions['labels'], data['Y'][2:4])
        self.assertEqual(len(fitted), 5)
        # Draft-only scaler/model sees train inputs of 1, never validation 10 or test 100.
        self.assertTrue((fitted[0] == 1).all())

    def test_offline_cache_scripts_and_real_small_ridge_smoke(self):
        data = add_history(fixture())
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'data.npz'
            save_npz(source, **data)
            environment = {**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}
            for script in ['train_linear.py', 'evaluate_frequency.py', 'evaluate_lru_test.py',
                           'baseline_lru.py', 'baseline_pass_lru.py']:
                result = subprocess.run([sys.executable, '-B', str(ROOT / script), '--dataset', str(source)],
                                        cwd=ROOT, env=environment, capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, script + '\n' + result.stderr)
            prediction = Path(tmp) / 'scores.npz'
            arrays = {k: v for k, v in data.items() if k not in ['X', 'Y', 'history', 'history_available', 'history_gap']}
            save_npz(prediction, **arrays, labels=data['Y'], scores=data['Y'].astype(np.float32))
            result = subprocess.run([sys.executable, '-B', str(ROOT / 'evaluate_hybrid.py'), '--dataset', str(prediction)],
                                    cwd=ROOT, env=environment, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_predictor_alpha_selection_and_metrics_export(self):
        from sklearn.linear_model import Ridge
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'data.npz'
            save_npz(source, **add_history(fixture()))
            for predictor in ['draft', 'history', 'combined']:
                output = Path(tmp) / (predictor + '.json')
                argv = ['compare_predictors.py', '--dataset', str(source),
                        '--predictor', predictor, '--alpha', '10', '--output', str(output)]
                with patch('sklearn.linear_model.Ridge', wraps=Ridge) as constructor, \
                     patch.object(sys, 'argv', argv), warnings.catch_warnings(), redirect_stdout(io.StringIO()):
                    warnings.simplefilter('ignore')
                    runpy.run_path(str(ROOT / 'compare_predictors.py'), run_name='__main__')
                    constructor.assert_called_once_with(alpha=10.0, solver='cholesky')
                    before = output.read_bytes()
                    with self.assertRaises(FileExistsError):
                        runpy.run_path(str(ROOT / 'compare_predictors.py'), run_name='__main__')
                    self.assertEqual(output.read_bytes(), before)
                result = json.loads(output.read_text())
                self.assertEqual(result['split'], 'validation')
                self.assertEqual(result['train_passes'], 2)
                self.assertEqual(result['evaluation_passes'], 2)
                self.assertEqual(len(result['evaluations']), 1)
                metrics = result['evaluations'][0]
                self.assertEqual(metrics['alpha'], 10.0)
                self.assertEqual(set(metrics['recall']), {'8', '16', '24', '32'})
                for k, recall in metrics['recall'].items():
                    self.assertAlmostEqual(recall, metrics['hits'][k] / metrics['needed'], places=6)
                    self.assertEqual(len(metrics['per_layer_recall'][k]), 48)
                    self.assertEqual(sum(metrics['per_layer_hits'][k]), metrics['hits'][k])
                    self.assertAlmostEqual(metrics['macro_recall'][k],
                                           np.mean(metrics['per_layer_recall'][k]))
                    for layer in range(48):
                        self.assertAlmostEqual(metrics['per_layer_recall'][k][layer],
                                               metrics['per_layer_hits'][k][layer]
                                               / metrics['per_layer_needed'][layer])
                self.assertEqual(sum(metrics['per_layer_needed']), metrics['needed'])

    def test_old_unlabelled_dataset_and_overwrite_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'old.npz'
            save_npz(path, X=fixture()['X'], Y=fixture()['Y'])
            with self.assertRaisesRegex(ValueError, 'workload hash'):
                load_dataset(path)
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                save_npz(path, **fixture())
            self.assertEqual(path.read_bytes(), before)

    def test_combiner_uses_valid_retry_and_refuses_ambiguous_successes(self):
        import collect_workload as collector
        from test_collector import FakeBackend
        rows, tokenizer, config, _ = collector.preflight(WORKLOAD, 2430)
        row = next(r for r in rows if r['id'] == 'mbpp_000005')
        config['selection'] = {'prompt_ids': [row['id']]}
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            directory = Path(tmp) / 'run'
            run = collector.Run(directory, rows, config)
            collector.execute(run, [row], tokenizer, FakeBackend)
            result = next(directory.glob('attempts/*/*/result.json'))
            result.write_text(result.read_text().replace('synthetic response', 'corrupt response'))
            collector.execute(run, [row], tokenizer, FakeBackend)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                data, report = combine_collections([directory], allow_partial=True)
            self.assertEqual(data['prompt_ids'].tolist(), [row['id']])
            self.assertEqual(len(report['source_runs'][0]['excluded_invalid_attempts']), 1)
            collector.execute(run, [row], tokenizer, FakeBackend)
            with self.assertRaisesRegex(collector.CollectionError, 'Multiple valid completed'):
                combine_collections([directory], allow_partial=True)


@unittest.skipUnless((PILOT / 'manifest.json').exists(), 'Local GPU pilot fixture is not distributed')
class PilotRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            cls.data, cls.report = combine_collections([PILOT], allow_partial=True)

    def test_pilot_arrays_exactly_match_original_217_passes(self):
        original = json.loads((PILOT / 'validation_report.json').read_text())
        self.assertEqual(len(self.data['X']), 217)
        self.assertEqual(self.report['completed_requests'], 3)
        self.assertEqual(len(self.report['missing_prompt_ids']), 497)
        for request in original['requests']:
            mask = self.data['prompt_ids'] == request['prompt_id']
            with np.load(ROOT / request['dataset'], allow_pickle=False) as old:
                for key in ['X', 'Y', 'routing', 'request_ids']:
                    np.testing.assert_array_equal(self.data[key][mask], old[key])
            self.assertEqual(set(self.data['splits'][mask]), {request['split']})
            self.assertEqual(set(self.data['attempt_ids'][mask]), {Path(request['attempt_dir']).name})
            np.testing.assert_array_equal(self.data['pass_indices'][mask], np.arange(mask.sum()))
        history = add_history(self.data)
        self.assertEqual(int(history['history_available'].sum()), 214)
        self.assertFalse(history['history_gap'].any())

    def test_partial_and_duplicate_collection_inputs_refused(self):
        with self.assertRaisesRegex(ValueError, 'Incomplete collection'):
            combine_collections([PILOT])
        with self.assertRaisesRegex(ValueError, 'Multiple completed'):
            combine_collections([PILOT, PILOT], allow_partial=True)


if __name__ == '__main__':
    unittest.main()
