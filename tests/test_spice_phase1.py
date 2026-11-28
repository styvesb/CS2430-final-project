"""Phase 1/2 SPICE pipeline on a tiny random Qwen3-MoE (CPU, about a minute).

Run: python -m unittest discover -s tests -p 'test_spice_phase1.py' -v
Needs torch, safetensors and transformers (the HF model is the reference only).
"""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
try:
    import transformers  # noqa: F401
    import safetensors  # noqa: F401
    from spice_tiny import hf_model, hf_pass, make_collection, save_checkpoint
    HAVE_HF = True
except ImportError:
    HAVE_HF = False

from baselines.spice import collect_states, export_tokens, qwen3


def quiet(fn, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args)


@unittest.skipUnless(HAVE_HF, 'needs transformers and safetensors')
class Phase1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.model = hf_model()
        save_checkpoint(cls.model, cls.root / 'model')
        cls.data = make_collection(cls.model, cls.root / 'coll',
                                   ['train'] * 4 + ['validation'] * 2 + ['test'], seed=1)
        np.savez(cls.root / 'data.npz', **cls.data)
        quiet(export_tokens.main, ['--dataset', str(cls.root / 'data.npz'), '--collections',
                                   str(cls.root / 'coll'), '--output', str(cls.root / 'tokens.npz')])
        cls.collect_args = ['--model-dir', str(cls.root / 'model'), '--dataset', str(cls.root / 'data.npz'),
                            '--tokens', str(cls.root / 'tokens.npz'), '--dtype', 'float32', '--device', 'cpu',
                            '--train-requests', '0']
        quiet(collect_states.main, cls.collect_args + ['--output', str(cls.root / 'states')])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_qwen3_layers_match_transformers(self):
        for fused in (False, True):
            directory = save_checkpoint(self.model, self.root / f'check_{fused}', fused=fused)
            config, weights = qwen3.Qwen3Config.load(directory), qwen3.Weights(directory)
            ids = torch.randint(0, config.vocab_size, (12,), generator=torch.Generator().manual_seed(3))
            states, logits = hf_pass(self.model, ids[:-3].tolist(), ids[-3:].tolist())
            h = weights.get('model.embed_tokens.weight')[ids]
            mask = torch.ones(12, 12, dtype=torch.bool).tril()
            for layer in range(config.num_hidden_layers):
                torch.testing.assert_close(h[-3:], states[layer], rtol=1e-5, atol=1e-6)
                h, _, _, router, _ = qwen3.decoder_layer(
                    h, torch.arange(12), mask, qwen3.load_attention(weights, layer, 'cpu', None),
                    qwen3.load_experts(weights, layer, config, 'cpu', None), config)
                torch.testing.assert_close(router[-3:], logits[layer], rtol=1e-5, atol=1e-6)

    def test_export_rebuilds_passes_and_context(self):
        tokens = np.load(self.root / 'tokens.npz')
        self.assertEqual(len(tokens['rows']), len(self.data['routing']))
        report = json.loads(str(tokens['report_json']))
        self.assertGreater(report['passes_shifted'], 0)     # recorded positions run ahead of true ones
        for entry, row in enumerate(tokens['rows']):
            r, p = tokens['request_index'][entry], tokens['pass_positions'][entry]
            sequence = tokens['sequence_tokens'][tokens['sequence_offsets'][r]:tokens['sequence_offsets'][r + 1]]
            self.assertEqual(p, self.data['true_positions'][row])
            self.assertEqual(tokens['recorded_positions'][entry], self.data['target_positions'][row])
            if p < len(sequence):       # the last pass may start one past the returned tokens
                self.assertEqual(tokens['pass_tokens'][entry][0], sequence[p])
            else:
                self.assertEqual(p, len(sequence))
        with self.assertRaises(SystemExit):   # never overwrite
            quiet(export_tokens.main, ['--dataset', str(self.root / 'data.npz'), '--collections',
                                       str(self.root / 'coll'), '--output', str(self.root / 'tokens.npz')])

    def test_export_rejects_mismatched_routing_and_missing_requests(self):
        bad = dict(self.data)
        bad['routing'] = bad['routing'].copy()
        bad['routing'][0, 0, 0] = (bad['routing'][0, 0, 0] + 1) % 8
        np.savez(self.root / 'bad.npz', **bad)
        with self.assertRaisesRegex(ValueError, 'differs from dataset'):
            export_tokens.export(self.root / 'bad.npz', [self.root / 'coll'])
        with self.assertRaises(SystemExit):
            export_tokens.export(self.root / 'data.npz', [self.root / 'nowhere'])
        _, report = export_tokens.export(self.root / 'data.npz', [self.root / 'nowhere'], allow_missing=True)
        self.assertEqual(report['rows'], 0)

    def test_collected_states_match_transformers(self):
        out = self.root / 'states'
        layout, tokens = np.load(out / 'layout.npz'), np.load(self.root / 'tokens.npz')
        check = json.loads((out / 'routing_check.json').read_text())
        self.assertEqual(check['summary']['mean_exact_set_fraction'], 1.0)
        L = self.model.config.num_hidden_layers
        for i, (entry, _, _, p) in enumerate(layout['passes']):
            r = tokens['request_index'][entry]
            context = tokens['sequence_tokens'][tokens['sequence_offsets'][r]:][:p].tolist()
            states, logits = hf_pass(self.model, context, tokens['pass_tokens'][entry].tolist())
            for layer in range(L):
                ours = collect_states.from_bits(np.load(out / 'states' / f'layer_{layer:02d}.npy')[i]).float()
                torch.testing.assert_close(ours, states[layer], rtol=1e-2, atol=1e-2)   # stored as bf16
                router = torch.from_numpy(np.load(out / 'router' / f'layer_{layer:02d}.npy')[i])
                torch.testing.assert_close(router, logits[layer], rtol=1e-5, atol=1e-5)
        self.assertTrue((out / 'complete.json').exists())
        self.assertFalse((out / 'checkpoint' / 'hidden.npy').exists())

    def test_collection_resumes_after_interruption(self):
        out = self.root / 'resumed'
        real = qwen3.load_experts

        def fail_at_layer_two(weights, layer, *args):
            if layer == 2:
                raise KeyboardInterrupt
            return real(weights, layer, *args)

        with mock.patch.object(qwen3, 'load_experts', fail_at_layer_two), self.assertRaises(KeyboardInterrupt):
            quiet(collect_states.main, self.collect_args + ['--output', str(out)])
        self.assertEqual(json.loads((out / 'progress.json').read_text())['next_layer'], 2)
        quiet(collect_states.main, self.collect_args + ['--output', str(out)])
        for sub in ('states', 'router', 'kv'):
            for path in sorted((self.root / 'states' / sub).glob('*.npy')):
                np.testing.assert_array_equal(np.load(path), np.load(out / sub / path.name))
        with self.assertRaises(SystemExit):   # complete runs are never redone
            quiet(collect_states.main, self.collect_args + ['--output', str(out)])
        other = self.collect_args[:-1] + ['1']
        with self.assertRaises(SystemExit):   # different inputs never reuse a directory
            quiet(collect_states.main, other + ['--output', str(self.root / 'states')])

    def test_spice_anchor_step_reproduces_target_routing(self):
        """With no history term, step 0 is the target's own attention + router on true states."""
        from baselines.spice import model as spice
        store = spice.StateStore(self.root / 'states')
        draft = spice.SPICEDraft.from_model_dir(self.root / 'model', 'cpu', torch.float32)
        torch.nn.init.zeros_(draft.context_to_logits.weight)
        for r in range(len(store.requests)):
            for anchor in range(store.config.num_hidden_layers):
                batch = spice.Batch(store, r, store.request_passes(r), anchor, 1, 'cpu', torch.float32)
                probs = draft.rollout(batch)[0][0]
                # Context K/V are stored in bf16, so attention differs slightly from the exact target.
                torch.testing.assert_close(probs, batch.target_probs[0], rtol=0, atol=2e-2)

    def test_train_predict_and_evaluate_pipeline(self):
        from baselines.spice import predict, train
        out = self.root / 'draft'
        args = ['--states', str(self.root / 'states'), '--model-dir', str(self.root / 'model'),
                '--output', str(out), '--steps', '60', '--eval-every', '30', '--batch-passes', '4',
                '--l-max', '2', '--device', 'cpu', '--dtype', 'float32', '--eval-requests', '2']
        quiet(train.main, args)
        history = json.loads((out / 'history.json').read_text())
        self.assertEqual([h['step'] for h in history], [30, 60])
        self.assertLess(history[-1]['train_route_kl'], history[0]['train_route_kl'] * 1.5)
        self.assertTrue((out / 'best.pt').exists() and (out / 'complete.json').exists())
        quiet(train.main, [a if a != '60' else '90' for a in args])   # resumes from step 60
        self.assertEqual(json.loads((out / 'history.json').read_text())[-1]['step'], 90)

        predictions = self.root / 'pred.npz'
        quiet(predict.main, ['--states', str(self.root / 'states'), '--model-dir', str(self.root / 'model'),
                             '--checkpoint', str(out / 'best.pt'), '--split', 'validation',
                             '--output', str(predictions), '--device', 'cpu', '--dtype', 'float32'])
        p = np.load(predictions)
        L, E = self.model.config.num_hidden_layers, self.model.config.num_experts
        validation_rows = np.flatnonzero(self.data['splits'] == 'validation')
        self.assertEqual(sorted(p['rows'].tolist()), validation_rows.tolist())
        self.assertEqual(p['scores'].shape, (len(validation_rows), L - 1, 2, E))
        np.testing.assert_allclose(p['scores'][:, 0, 0].sum(-1), 3, rtol=1e-2)    # 3 tokens' probabilities
        self.assertTrue(np.isnan(p['confidence'][:, L - 2, 1]).all())               # past the last layer
        report = json.loads(str(p['report_json']))
        self.assertEqual(set(report['rollout_ms_by_depth']), {'1', '2'})


class PrecomputedPredictionsTests(unittest.TestCase):
    """evaluate.py consumes predict.py output (48-layer synthetic dataset, no model)."""

    def test_evaluate_runs_spice_policies_from_predictions(self):
        from tests.test_spice_baselines import EvaluateCliTests
        from baselines.spice import evaluate
        data = EvaluateCliTests()._dataset()
        rows = np.flatnonzero(data['splits'] == 'validation')
        rng = np.random.default_rng(0)
        scores = rng.random((len(rows), 47, 6, 128)).astype(np.float16)
        confidence = np.full((len(rows), 47, 6), 0.9, np.float32)
        confidence[:, -5:] = np.nan
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / 'data.npz'
            dataset.write_bytes(b'placeholder')
            np.savez(root / 'pred.npz', rows=rows, scores=scores, confidence=confidence,
                     report_json=np.asarray(json.dumps(dict(split='validation'))))
            argv = ['--dataset', str(dataset), '--output', str(root / 'out'), '--capacities', '8',
                    '--workers', '1', '--policies', 'demand,spice', '--spice-predictions', str(root / 'pred.npz'),
                    '--limit-requests', '1']
            with mock.patch.object(evaluate, 'load_dataset', return_value=data):
                quiet(evaluate.main, argv)
                np.savez(root / 'test.npz', rows=rows, scores=scores, confidence=confidence,
                         report_json=np.asarray(json.dumps(dict(split='test'))))
                other = [a.replace('pred.npz', 'test.npz').replace(str(root / 'out'), str(root / 'out2'))
                         for a in argv]
                with self.assertRaises(SystemExit):     # predictions for another split are refused
                    quiet(evaluate.main, other)
            residency = json.loads((root / 'out' / 'residency.json').read_text())
            spice_rows = [r for r in residency if r['policy'] == 'spice']
            self.assertEqual(len(spice_rows), 1)
            self.assertGreater(spice_rows[0]['speculative_loads'], 0)
            prediction = json.loads((root / 'out' / 'prediction.json').read_text())
            self.assertEqual({r['horizon'] for r in prediction if r['predictor'] == 'spice'}, set(range(1, 7)))


if __name__ == '__main__':
    unittest.main()
