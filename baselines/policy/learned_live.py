"""Live (GPU) integration of the learned time-to-next-use eviction scorer; opt-in, nothing runs unless `install_class` is called.

The scorer (`learned_evict.LearnedEvictMixin`) is mixed into the live `ResidencyScheduler` instance by swapping its class for a
subclass, and restored exactly by `uninstall`. Per verification pass it needs two draft-based score vectors (current-pass and
next-pass ridge heads, mean over the four out-of-fold heads). `EnsembleReadout` computes both on the GPU from the same two
draft states the deployed residual head reads (`LearnedLiveObserver` adds it next to that head and keys the result by the
bytes of the deployed head's scores, as `DualPredictor` does). Passes without such scores (prefill, demand-only) run plain ENU
and do not touch the scorer's history, which matches the replay where only guided verification passes exist.

Order in the runner: `uninstall` -> `install_class` -> `adaptive.install` (so its captured originals are the mixin's) -> `install_hook`.
"""
import copy
import importlib
import pickle
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from residency.live_predictors import LiveObserver

from .learned_evict import LearnedEvictMixin

KEYS = 48 * 128


def load_model(path):
    """Unpickle a scorer; classes pickled from a `python -m` run carry the module name __main__."""
    class Remap(pickle.Unpickler):
        def find_class(self, module, name):
            if module == '__main__':
                for candidate in ('baselines.policy.learned_mlp', 'baselines.policy.twotower'):
                    mod = importlib.import_module(candidate)
                    if hasattr(mod, name):
                        return getattr(mod, name)
            return super().find_class(module, name)
    with open(path, 'rb') as fh:
        return Remap(fh).load()


class GpuDistMLP:
    """`NumpyDistMLP.predict` on the GPU (same weights, float32) for the 6,144-row pass-start call. Runs on its own CUDA stream so
    the readback waits for this small kernel only, never for the model's queued work."""

    def __init__(self, cpu_model, device='cuda'):
        assert not getattr(cpu_model, 'needs_keys', False)
        self.cols = cpu_model.cols
        t = lambda a: torch.from_numpy(np.asarray(a, np.float32)).to(device)
        self.mean, self.std = t(cpu_model.mean), t(cpu_model.std)
        self.weights, self.biases = [t(w) for w in cpu_model.weights], [t(b) for b in cpu_model.biases]
        self.horizon = cpu_model.horizon
        self.stream = torch.cuda.Stream()

    @torch.inference_mode()
    def predict(self, X):
        with torch.cuda.stream(self.stream):
            X = np.asarray(X, np.float32)
            h = (torch.from_numpy(np.ascontiguousarray(X if self.cols is None else X[:, self.cols])).cuda() - self.mean) / self.std
            for i, (w, b) in enumerate(zip(self.weights, self.biases)):
                h = h @ w + b
                if i < len(self.weights) - 1:
                    h = torch.nn.functional.silu(h)
            survive = 1.0 - torch.softmax(h, 1).cumsum(1)             # P(N > k), k = 0..CAP
            k = survive.shape[1] if self.horizon is None else min(self.horizon, survive.shape[1])
            out = survive[:, :k].sum(1).cpu().numpy()                 # synchronises this stream only
        return out


def load_artifacts(directory, horizon=4, gpu_ahead=False):
    """gpu_ahead=True evaluates both scorers on the GPU (the name is historical)."""
    """(ahead model, ran model, prior frequency) of a trained scorer directory; horizon truncates E[N] (lrnh(H))."""
    directory = Path(directory)
    models = []
    for name in ('ahead', 'ran'):
        m = copy.copy(load_model(directory / f'{name}.pkl'))
        if horizon is not None:
            m.horizon = horizon
        models.append(m)
    if gpu_ahead:
        for i, name in enumerate(('ahead', 'ran')):
            cpu = models[i]; models[i] = GpuDistMLP(cpu)
            width = 11 if name == 'ahead' else 10
            x = np.random.default_rng(2430).standard_normal((2 * KEYS, width)).astype(np.float32)
            a, b = cpu.predict(x), models[i].predict(x)
            print(f'LEARNED_{name.upper()}_GPU', dict(max_abs_diff=float(np.abs(a - b).max()), scale=float(np.abs(a).max())), flush=True)
            assert np.abs(a - b).max() <= 1e-3 * max(1.0, np.abs(a).max())
    return models[0], models[1], np.load(directory / 'prior_freq.npy')


class EnsembleReadout:
    """GPU evaluation of the mean of the four fold heads: x (1, 2, 2048) draft states -> (1, 12288) = [current | next] scores.

    Each fold head is (x - mean) / std @ W + ybar; the mean over folds is folded into one affine map (float32, no TF32).
    """

    def __init__(self, directory, device='cuda'):
        Ws, bs = [], []
        for k in range(4):
            with np.load(Path(directory) / f'heads_fold{k}.npz') as d:
                mean, std, W, ybar = (torch.from_numpy(d[n].astype(np.float32)).to(device) for n in ('mean', 'std', 'W', 'ybar'))
            Ws.append(W / std[:, None]); bs.append(ybar - (mean / std) @ W)
            del W
        self.W = torch.stack(Ws).mean(0).contiguous(); self.b = torch.stack(bs).mean(0).contiguous()
        del Ws, bs
        torch.cuda.synchronize()
        assert self.W.shape == (4096, 12288) and not torch.backends.cuda.matmul.allow_tf32

    @torch.inference_mode()
    def __call__(self, features):
        x = features.half().float().reshape(1, 4096)          # the training traces were stored in float16
        return x @ self.W + self.b


def cpu_reference(directory, features):
    """Same quantity on the CPU exactly as the offline replay computes it (for the start-up check)."""
    x = np.asarray(features, np.float16).astype(np.float32).reshape(1, 4096)
    out = np.zeros((1, 12288), np.float32)
    for k in range(4):
        with np.load(Path(directory) / f'heads_fold{k}.npz') as d:
            out += (((x - d['mean']) / d['std']) @ d['W'] + d['ybar']) / 4
    return out


class LearnedLiveObserver(LiveObserver):
    """The deployed residual-head observer plus the ensemble ridge scores (`side`) for the learned scorer."""

    def __init__(self, base, readout):
        self.side_readout = readout
        super().__init__(base.policy, dict(base.readouts, lrn=readout), base.execution)
        self.artifact_sha256 = getattr(base, 'artifact_sha256', self.artifact_sha256)

    def reset(self):
        super().reset()
        self.side = {}
        self.lrn_ns = 0

    @torch.inference_mode()
    def publish_gpu(self, identity, steps):
        super().publish_gpu(identity, steps)
        if self.pending is None:
            return
        start = perf_counter_ns()
        out = self._run('lrn', torch.stack(steps, 1)).float().cpu().numpy().reshape(-1)
        if not np.isfinite(out).all():
            raise ValueError('Non-finite ensemble head scores')
        while len(self.side) >= 4:
            self.side.pop(next(iter(self.side)))
        self.side[self.pending[1].astype(np.float32).tobytes()] = (out[:KEYS].copy(), out[KEYS:].copy())
        self.lrn_ns += perf_counter_ns() - start


STAT_KEYS = ('start_pass_ns', 'record_ns', 'victim_ns', 'victim_noinput_ns', 'passes_with_inputs', 'passes_without_inputs', 'victims')


def install_class(scheduler, models, prior_freq):
    """Swap the scheduler instance's class for the learned-eviction subclass (flat pools only)."""
    if isinstance(scheduler, LearnedEvictMixin):
        raise RuntimeError('Learned eviction is already installed; uninstall first')
    if getattr(scheduler.cache, 'pages', 1) > 1:
        raise RuntimeError('Learned eviction supports flat pools only')
    if scheduler.eviction_rule != 'enu':
        raise RuntimeError("Learned eviction needs a scheduler built with VPR_EVICTION_RULE=enu")
    base = scheduler.__class__

    class LearnedLive(LearnedEvictMixin, base):
        def _start_pass(self):
            t = perf_counter_ns()
            try:
                return super()._start_pass()
            finally:
                self._lrn_stats['start_pass_ns'] += perf_counter_ns() - t

        def _record_layer_use(self, layer):
            t = perf_counter_ns()
            try:
                return super()._record_layer_use(layer)
            finally:
                self._lrn_stats['record_ns'] += perf_counter_ns() - t

        def _victim(self, *, mandatory):
            t = perf_counter_ns(); scored = self._inputs_ok          # passes without inputs run plain ENU: not the scorer's cost
            try:
                return super()._victim(mandatory=mandatory)
            finally:
                self._lrn_stats['victim_ns' if scored else 'victim_noinput_ns'] += perf_counter_ns() - t
                self._lrn_stats['victims'] += 1

    LearnedLive.__name__ = 'Learned' + base.__name__
    scheduler._lrn_base = base
    scheduler._lrn_stats = dict.fromkeys(STAT_KEYS, 0)
    scheduler.__class__ = LearnedLive
    scheduler.configure_learned(models, prior_freq, batched_ran=True)


def install_hook(scheduler, observer):
    """Outermost begin_pass wrapper: hand this pass's ensemble head scores to the scorer (or mark the pass as input-less).
    observer=None: the no-draft control. A scorer trained without the draft columns ignores the scores, so zeros are passed."""
    inner = scheduler.begin_pass
    zeros = (np.zeros(KEYS, np.float32), np.zeros(KEYS, np.float32))

    def begin_pass(scores=None):
        side = None if scores is None else zeros if observer is None else observer.side.get(np.asarray(scores, dtype=np.float32).tobytes())
        if side is None:
            scheduler.clear_pass_inputs(); scheduler._lrn_stats['passes_without_inputs'] += 1
        else:
            scheduler.set_pass_inputs(*side); scheduler._lrn_stats['passes_with_inputs'] += 1
        return inner(scores)

    scheduler.begin_pass = begin_pass


def uninstall(scheduler):
    """Restore the original class and drop the instance patches; a no-op when nothing is installed."""
    if not isinstance(scheduler, LearnedEvictMixin):
        return
    scheduler.__dict__.pop('begin_pass', None)
    scheduler.__class__ = scheduler._lrn_base
    for name in ('_lrn_base', 'learned', 'hs', 's_cur', 's_next', 's_topic', '_en_ahead', '_en_ran', '_fresh', '_inputs_ok', 'draft', '_ver', '_score_key', '_score', '_ord', '_new', '_pos', 'fast_victim'):
        scheduler.__dict__.pop(name, None)


def diagnostics(scheduler):
    if not isinstance(scheduler, LearnedEvictMixin):
        return None
    return dict(scheduler._lrn_stats)
