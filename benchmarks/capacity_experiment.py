"""Real-model cache-capacity experiment for the bottleneck investigation (GPU, one startup per run).

Protocol follows residency.system_benchmark (same ten prompts, engine arguments, sampling,
cold expert cache before every request, async transfers, tracing and profiling off), with three
differences that are recorded in config.json:
  * the expert cache may have any number of slots (legacy byte-budget interface), not only 8/64;
  * modes are a subset: demand, learned heads, oracle (no Belady, which is validated for 8/64 only);
  * an additional longer generation length can be measured.
It imports whichever `residency` package is first on sys.path, so the same script measures the
original code and the prototype worktree. Nothing in either source tree is modified.

Every request must reproduce the reference token IDs and speculative work for its prompt and length;
24-token outputs are also compared with the token IDs saved by the midterm benchmark.
"""
import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

from residency.system_benchmark import SystemWorker, PROMPTS, HEADS
from residency.measurement import audit_accounting

SLOT_BYTES = 9437184

if os.getenv('VPR_RELAX_SPECULATION_CHECK') == '1':
    # Runtime-only, in this process (the engine process imports this module for the worker class before it builds
    # the model): accept fixed speculation depths 1-3 on the CPU-backed path. Every other condition of the fork's
    # check is kept, and no file of the vLLM fork is modified. Heads and oracle remain defined for depth 2 only.
    import torch as _torch
    import vllm.model_executor.layers.fused_moe.cpu_backed as _cpu_backed

    def _relaxed_validate_speculation(spec, async_scheduling=False):
        if spec is None:
            return
        draft = spec.draft_model_config
        hf = getattr(draft.hf_config, 'model', draft.hf_config)
        if (async_scheduling or spec.method != 'eagle3' or spec.num_speculative_tokens not in (1, 2, 3)
                or spec.enable_adaptive_verification or spec.num_speculative_tokens_per_batch_size is not None
                or spec.rejection_sample_method != 'standard' or draft.quantization is not None
                or draft.dtype != _torch.bfloat16 or hf.model_type != 'llama'
                or draft.architectures != ['LlamaForCausalLMEagle3'] or hf.hidden_size != 2048 or hf.num_hidden_layers != 1):
            raise ValueError('CPU-backed speculation (relaxed check) supports only synchronous fixed 1-3 token BF16 dense Llama EAGLE-3')
    _cpu_backed.validate_speculation = _relaxed_validate_speculation
MIDTERM = 'experiments/vpr_system_20261106_v2/slots64/measured.jsonl'


COMBINER = '/home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step25_combiner/prefetch_combiner.npz'
NEXT_HEAD = '/home/ubuntu/cs2430-project/experiments/bottleneck_20261123T011513Z/step14_next_pass/next_pass_head.npz'


class NextPassArtifact:
    """Ridge head from the pass-n draft features to expert demand in pass n+1 (step14), with the
    logistic combiner weights the scheduler's enu_next rule needs. Same preprocessing as training."""
    def __init__(self, path, expected_sha256=None):
        import numpy as np
        if expected_sha256 is not None and sha(path) != expected_sha256: raise ValueError('Next-pass head SHA-256 mismatch')
        with np.load(path, allow_pickle=False) as d:
            self.mean, self.std, self.W, self.ybar = (d[k].astype(np.float32) for k in ('mean', 'std', 'W', 'ybar'))
            self.combiner = d['combiner'].astype(np.float64)
        assert self.W.shape == (4096, 6144) and self.combiner.shape == (5,)
        # VPR_NEXT_HEAD_GPU=1 (step28): the 4096x6144 product runs on the GPU instead of sweeping 100 MB of host memory
        # every pass. Same weights and arithmetic in float32; the two results are compared once here.
        self.gpu = os.getenv("VPR_NEXT_HEAD_GPU", "0") == "1"
        if self.gpu:
            import torch
            self._W = torch.from_numpy(self.W).cuda(); self._ybar = torch.from_numpy(self.ybar).cuda()
            x = np.random.default_rng(2430).standard_normal((1, 4096)).astype(np.float32)
            host = (x @ self.W + self.ybar).reshape(48, 128).astype(np.float32)
            self.project(x); start = time.perf_counter(); device = self.project(x); elapsed = time.perf_counter() - start
            self.gpu_check = dict(max_abs_diff=float(np.abs(host - device).max()), score_scale=float(np.abs(host).max()), project_ms=elapsed * 1e3)
            print("NEXT_HEAD_GPU", json.dumps(self.gpu_check), flush=True)
            assert self.gpu_check["max_abs_diff"] <= 1e-4 * max(1.0, self.gpu_check["score_scale"])

    def preprocess(self, draft_features):
        import numpy as np
        features = np.asarray(draft_features)
        if features.shape != (2, 2048) or not np.isfinite(features).all(): raise ValueError('Expected finite (2,2048) draft features')
        x = features.astype(np.float16).astype(np.float32).reshape(1, 4096)
        return (x - self.mean) / self.std

    def project(self, x):
        import numpy as np
        if getattr(self, "gpu", False):
            import torch
            with torch.no_grad():
                scores = (torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).cuda() @ self._W + self._ybar).reshape(48, 128).cpu().numpy()
        else:
            scores = (x @ self.W + self.ybar).reshape(48, 128).astype(np.float32)
        if not np.isfinite(scores).all(): raise ValueError("Non-finite prediction")
        return scores


def gpu_mlp(MLPArtifact):
    """VPR_MLP_HEAD_GPU=1 (step28): the fork's MLP head with its two matrix products on the GPU. Same weights, float32;
    the CPU and GPU results are compared once when the head is loaded. The fork's class is not changed."""
    import numpy as np, torch
    class GpuMLPArtifact(MLPArtifact):
        def __init__(self, path, *, expected_sha256=None):
            super().__init__(path, expected_sha256=expected_sha256)
            self._w1t = torch.from_numpy(np.ascontiguousarray(self.w1.T)).cuda(); self._b1 = torch.from_numpy(self.b1).cuda()
            self._w2t = torch.from_numpy(np.ascontiguousarray(self.w2.T)).cuda(); self._b2 = torch.from_numpy(self.b2).cuda()
            x = np.random.default_rng(2430).standard_normal((1, 4096)).astype(np.float32)
            host = MLPArtifact.project(self, x); start = time.perf_counter(); MLPArtifact.project(self, x); host_ms = (time.perf_counter() - start) * 1e3
            self.project(x); start = time.perf_counter(); device = self.project(x); elapsed = time.perf_counter() - start
            self.gpu_check = dict(max_abs_diff=float(np.abs(host - device).max()), score_scale=float(np.abs(host).max()),
                                  project_ms=elapsed * 1e3, host_project_ms=host_ms)
            print("MLP_HEAD_GPU", json.dumps(self.gpu_check), flush=True)
            assert self.gpu_check["max_abs_diff"] <= 1e-4 * max(1.0, self.gpu_check["score_scale"])

        def project(self, x):
            if x.shape != (1, 4096) or x.dtype != np.float32: raise ValueError('Expected preprocessed float32 (1,4096) input')
            with torch.no_grad():
                hidden = torch.relu(torch.from_numpy(np.ascontiguousarray(x)).cuda() @ self._w1t + self._b1)
                scores = (hidden @ self._w2t + self._b2).reshape(48, 128).cpu().numpy()
            if not np.isfinite(scores).all(): raise ValueError('Non-finite prediction')
            return scores
    return GpuMLPArtifact


class DualPredictor:
    """Both heads on the same draft features: the current-pass head's scores are returned (they drive prefetch), and the
    next-pass head's scores are kept next to them, keyed by the returned array's bytes, for the scheduler's eviction rule."""
    def __init__(self, pass_head, next_head):
        self.pass_head, self.next_head, self.side = pass_head, next_head, {}

    def preprocess(self, draft_features):
        self._features = draft_features
        return self.pass_head.preprocess(draft_features)

    def project(self, x):
        scores = self.pass_head.project(x)
        while len(self.side) >= 4: self.side.pop(next(iter(self.side)))
        self.side[scores.tobytes()] = self.next_head.project(self.next_head.preprocess(self._features))
        return scores


def exact_oracle(path):
    """Oracle replay whose scores are positive exactly for the experts the pass will use (per layer: n..1 for the n
    needed experts in the oracle's own order, <= 0 for the rest). With a score threshold of 0.5 and a budget of at
    least 24 the scheduler then prefetches every needed expert that is not resident, and nothing else."""
    import numpy as np
    from residency.oracle import OracleTrace

    class ExactOracle(OracleTrace):
        def begin(self, identity, tokens, positions):
            scores = super().begin(identity, tokens, positions)
            if scores is not None:
                routing = np.asarray(self.active['record']['routing'])
                for layer in range(48):
                    scores[layer] -= 128 - len(set(routing[layer].reshape(-1).tolist()))
                # step29: what the following recorded verification pass of the same request uses (+30 = used, -30 = not),
                # for the eviction rule of mode 'oraclexn'. All -30 after the request's last recorded pass.
                self.next_side = np.full((48, 128), -30.0, dtype=np.float32)
                following = self.records[self.cursor + 1] if self.cursor + 1 < len(self.records) else None
                if following is not None and following['request'] == self.active['record']['request']:
                    for layer, rows in enumerate(following['routing']):
                        self.next_side[layer, sorted({int(e) for row in rows for e in row})] = 30.0
            return scores
    return ExactOracle(path, 'replay')


def check_adaptive_head(artifact_head, mode, guided):
    """A calibrator is only valid for the head whose scores it was fitted on. Artifacts without head_name predate the residual
    head and are Ridge; one that mixes heads says head_name='mixed' and relies on its policy names. Oracle modes have no head."""
    wanted = 'residual' if mode == 'new_resid' else 'ridge'
    if guided and mode not in ('oracle', 'record') and artifact_head not in (wanted, 'mixed'):
        raise ValueError(f"adaptive file was calibrated for the {artifact_head!r} head but mode {mode!r} uses {wanted!r}")


class CapacityWorker(SystemWorker):
    def set_capacity_mode(self, mode, path, artifacts, preserve=False):
        """SystemWorker.set_system_mode without the 8/64-slot assertion and without Belady."""
        from residency import execution_trace as xt
        from residency.artifact import RidgeArtifact, MLPArtifact
        from residency.observation import RidgeObserver
        from residency.oracle import OracleTrace
        import residency
        assert not xt.active() and os.getenv('VPR_TRACE_EXECUTION', '0') == '0'
        # 'new_mlp:2' = new_mlp with a prefetch budget of 2 experts per layer; 'new_mlp:24:-0.85' = of the top 24, only
        # experts scoring at least -0.85 (the MLP's scores are logits); 'oraclex' = oracle that prefetches exactly the needed experts.
        # A fourth field limits prefetch to that many loads per layer step ('new_mlp:16:0.85:1'); a '+h' suffix on a head
        # ('new_mlp+h:16:0.85:1') combines its score with the scheduler's use rate (weights from step25_combiner).
        # A fifth field is the limit at the start of a pass ('new_mlp:16:0.85:1:8').
        # A sixth field gates prefetch: only in a pass that follows a pass with at least that many loads ('new_mlp:16:0.85:1::200').
        mode, _, adaptive_policy = mode.partition('@')   # opt-in 'head@policy': adaptive admission (residency/adaptive.py)
        # opt-in 'new_resid@policy+lrn': the policy's admission plus learned time-to-next-use eviction (baselines/policy/learned_live.py)
        # '+lrnnd' = the same scorer trained without any draft feature (control: does the draft information matter?)
        nodraft = adaptive_policy.endswith('+lrnnd')
        learned = adaptive_policy.endswith('+lrn') or nodraft
        if learned: adaptive_policy = adaptive_policy.removesuffix('+lrnnd').removesuffix('+lrn'); assert adaptive_policy and mode == 'new_resid', "'+lrn' needs head new_resid and a policy"
        mode, budget, floor, rate, burst, gate = (mode.split(':') + ['', '', '', '', ''])[:6]
        # step29: a '+g' suffix ('dual+g:16:0.85:1', 'oraclexn+g:32:0.5:1') lets the eviction estimate read the current-pass
        # scores for layers that have not run yet (scheduler.evict_pass_scores, prototype worktree 7).
        # 'oraclexn' = exact oracle for prefetch plus exact knowledge of the following pass for eviction; with a budget of
        # 0 ('oraclexn:0') only the eviction side is used.
        gapfix = mode.endswith('+g')
        if gapfix: mode = mode[:-2]
        # 'oraclebel' / 'oraclexbel' = oracle / exact-oracle prefetch plus Belady (farthest-next-use) eviction. The future is the
        # recorded routing of EVERY layer call of the request, prefill included (residency/future_belady.py); any capacity.
        belady = mode in ('oraclebel', 'oraclexbel')
        if belady: mode = mode[:-3]
        both = mode == 'oraclexn'
        exact = mode in ('oraclex', 'oraclexn')
        if exact: mode, budget, floor = 'oracle', budget if budget != '' else '32', '0.5'
        combine = mode.endswith('+h')
        if combine: mode = mode[:-2]
        # 'dual:16:0.85:1' = MLP head for (rate-limited) prefetch and next-pass ridge head for eviction, in the same pass.
        dual = mode == 'dual'
        e = self.model_runner.get_model()._residency_execution
        assert e.transfer_mode == 'async' and not e.scheduler.active
        e.cache.drain_transfers(); e.oracle_trace = e.scheduler.oracle_trace = None
        for name in ('VLLM_RESIDENCY_ORACLE_RECORD', 'VLLM_RESIDENCY_ORACLE_REPLAY'):
            os.environ.pop(name, None)
        setup = self.set_residency_comparison_mode('demand', preserve)   # preserve=True keeps the cache from the previous request
        tracker = self.model_runner._proposal_tracker()
        if not hasattr(self, '_heads'):
            self._heads = {}
            mlp_class = gpu_mlp(MLPArtifact) if os.getenv('VPR_MLP_HEAD_GPU', '0') == '1' else MLPArtifact
            for name, artifact in artifacts.items():
                predictor = (NextPassArtifact if name == 'next_ridge' else mlp_class if name == 'new_mlp' else RidgeArtifact)(artifact['path'], expected_sha256=artifact['sha256'])
                observer = RidgeObserver(predictor); observer.artifact_load_count = 1; observer.artifact_sha256 = artifact['sha256']
                self._heads[name] = observer
        if dual and not hasattr(self, '_dual'):
            self._dual = RidgeObserver(DualPredictor(self._heads['new_mlp'].predictor, self._heads['next_ridge'].predictor))
            self._dual.artifact_load_count = 1; self._dual.artifact_sha256 = artifacts['new_mlp']['sha256']
        scheduler = e.scheduler
        if 'begin_pass' in scheduler.__dict__: del scheduler.begin_pass
        if dual:
            import numpy as np
            begin_pass, side = scheduler.begin_pass, self._dual.predictor.side
            def dual_begin_pass(scores=None):
                if scores is not None:
                    scheduler.dual_next_scores = side.get(np.asarray(scores, dtype=np.float32).tobytes())
                    assert scheduler.dual_next_scores is not None, 'no next-pass scores for this prediction'
                return begin_pass(scores)
            scheduler.begin_pass = dual_begin_pass
        runner = self.model_runner
        runner.speculator._live_predictor = None          # only 'new_resid' uses the live GPU readout hooks
        if mode == 'new_resid':
            # Whole-pass residual MLP (union_residual_rankloss), BF16 CUDA-graph readout as in residency.live_predictor_benchmark.
            if not hasattr(self, '_resid_observer'):
                from residency.live_predictors import GraphReadout, LiveObserver
                from residency.system_benchmark import sha
                ckpt = Path(os.environ.get('VPR_RESIDUAL_CKPT', 'experiments/alternative_predictors_20261128_v1/union_residual_rankloss/best.pt')).resolve()
                artifact = dict(path=str(ckpt), sha256=sha(ckpt), kind='union_residual', positions=2)
                self._resid_observer = LiveObserver('union_residual', {'union_residual': GraphReadout(artifact, 2)}, e)
                self._resid_observer.artifact_sha256 = artifact['sha256']
            observer = self._resid_observer
            if learned and not nodraft:
                if not hasattr(self, '_lrn_observer'):
                    from baselines.policy import learned_live
                    d = os.environ['VPR_LEARNED_DIR']
                    readout = learned_live.EnsembleReadout(d)
                    import numpy as np, torch
                    x = np.random.default_rng(2430).standard_normal((1, 2, 2048)).astype(np.float32)
                    host = learned_live.cpu_reference(d, x); device = readout(torch.from_numpy(x).cuda()).cpu().numpy()
                    check = dict(max_abs_diff=float(np.abs(host - device).max()), score_scale=float(np.abs(host).max()))
                    print('LEARNED_HEADS_GPU', json.dumps(check), flush=True); assert check['max_abs_diff'] <= 1e-3 * max(1.0, check['score_scale'])
                    self._lrn_observer = learned_live.LearnedLiveObserver(self._resid_observer, readout)
                observer = self._lrn_observer
            tracker.observer = observer; observer.reset()
            observer.enabled = observer.guided = True
            runner.speculator._live_predictor = observer
        if mode in self._heads or dual:
            tracker.observer = self._dual if dual else self._heads[mode]
            observer = tracker.observer; observer.mailbox.discard()
            for key in observer.stats: observer.stats[key] = 0
            observer.rejected.clear(); observer.samples.clear()
        if mode in ('oracle', 'record'):
            if mode == 'record':
                trace = OracleTrace(path, 'record')
            else:
                if not hasattr(self, '_oracles'): self._oracles = {}
                if (path, exact) not in self._oracles:
                    os.environ['VLLM_RESIDENCY_EVICTION_POLICY'] = 'default'
                    self._oracles[(path, exact)] = exact_oracle(path) if exact else OracleTrace(path, 'replay')
                trace = self._oracles[(path, exact)]; trace.reset()
            os.environ['VLLM_RESIDENCY_ORACLE_RECORD' if mode == 'record' else 'VLLM_RESIDENCY_ORACLE_REPLAY'] = path
            e.oracle_trace = e.scheduler.oracle_trace = trace
            if both:
                oracle_begin, oracle_trace = scheduler.begin_pass, trace
                def both_begin_pass(scores=None):
                    if scores is not None:
                        scheduler.dual_next_scores = oracle_trace.next_side
                        assert scheduler.dual_next_scores is not None, 'no next-pass oracle for this pass'
                    return oracle_begin(scores)
                scheduler.begin_pass = both_begin_pass
        policy = 'belady' if belady else 'default'
        e.scheduler.eviction_policy = policy; os.environ['VLLM_RESIDENCY_EVICTION_POLICY'] = policy
        from residency.future_belady import FullForwardTrace
        previous = getattr(e.scheduler, 'full_trace', None)
        if previous is not None: previous.close()
        e.scheduler.full_trace = None
        full_path = str(path) + '.full.jsonl'
        if mode == 'record':        # the reference run also records every MoE layer call (prefill included) for the Belady modes
            e.scheduler.full_trace = FullForwardTrace(full_path, 'record')
        elif belady:
            if not hasattr(self, '_full_traces'): self._full_traces = {}
            if full_path not in self._full_traces: self._full_traces[full_path] = FullForwardTrace(full_path, 'replay')
            full = self._full_traces[full_path].prepare(e.cache.group_capacity)
            full.attach(e.scheduler); full.reset()
        e.scheduler.score_tie_rule = 'expert_id'
        guided = mode not in ('demand', 'record')
        # next_ridge: scores are next-pass estimates used only for eviction (scheduler rule enu_next), never for prefetch.
        e.prefetch_budget = 0 if mode == 'next_ridge' else int(budget) if budget else 8
        if floor: assert hasattr(e.scheduler, 'prefetch_min_score'), 'score threshold needs the planning prototype'
        if hasattr(e.scheduler, 'prefetch_min_score'): e.scheduler.prefetch_min_score = float(floor) if floor else None
        if rate or combine: assert hasattr(e.scheduler, 'prefetch_rate') and e.scheduler.plan_fast, 'rate limit and combiner need the planning prototype with --plan-fast'
        if hasattr(e.scheduler, 'prefetch_rate'):
            e.scheduler.prefetch_rate = int(rate) if rate else None
            if burst: assert rate and hasattr(e.scheduler, 'prefetch_burst')
            if hasattr(e.scheduler, 'prefetch_burst'): e.scheduler.prefetch_burst = int(burst) if burst else None
            if gate: assert hasattr(e.scheduler, 'prefetch_min_pass_loads')
            if hasattr(e.scheduler, 'prefetch_min_pass_loads'): e.scheduler.prefetch_min_pass_loads = int(gate) if gate else None
            if combine and not hasattr(self, '_combiner'):
                import numpy as np
                with np.load(COMBINER, allow_pickle=False) as d: self._combiner = d['weights_not_previous'].astype(np.float64)
            e.scheduler.prefetch_combiner = self._combiner if combine else None
        if mode == 'next_ridge' or dual or both: assert getattr(e.scheduler, 'next_rule', False), 'next_ridge, dual and oraclexn need VPR_EVICTION_RULE=enu_next'
        if dual or both: assert hasattr(e.scheduler, 'dual_next_scores') and e.scheduler.plan_fast
        if hasattr(e.scheduler, 'next_combiner'):
            import numpy as np
            # oraclexn: the next-pass "score" is +30/-30, so weights [0, 1, 0, 0, 0] give a probability of 1 or 0.
            e.scheduler.next_combiner = (np.array([0.0, 1.0, 0.0, 0.0, 0.0]) if both
                                         else self._heads['next_ridge'].predictor.combiner if mode == 'next_ridge' or dual else None)
        if gapfix: assert hasattr(e.scheduler, 'evict_pass_scores') and (dual or both), "'+g' needs prototype worktree 7 and a mode with both score sets"
        if hasattr(e.scheduler, 'evict_pass_scores'):
            e.scheduler.evict_pass_scores = ('positive' if both else 'sigmoid') if gapfix else None
        os.environ['VLLM_RESIDENCY_GUIDED'] = '1' if guided else '0'
        e.configure_guidance(guided)
        self.model_runner._proposal_tracker()
        assert preserve or len(e.cache.resident) == 0
        from residency import adaptive
        from baselines.policy import learned_live
        learned_live.uninstall(e.scheduler)   # outermost patch first; a no-op unless learned eviction ran before
        adaptive.uninstall(e.scheduler)       # every request starts from the default scheduler; a no-op unless a policy ran before
        adaptive_setup = None
        if adaptive_policy:
            if not hasattr(self, '_adaptive_configs'):
                with open(os.environ['VPR_ADAPTIVE_FILE']) as f:
                    artifact_json = json.load(f)
                self._adaptive_head = artifact_json.get('head_name', 'ridge')
                self._adaptive_configs = {k: adaptive.AdaptiveConfig.from_json(v) for k, v in artifact_json['policies'].items()}
            check_adaptive_head(self._adaptive_head, mode, guided)
            config = self._adaptive_configs[adaptive_policy]
            assert guided or not config.admission, 'adaptive admission needs a predictor mode'
            if learned:
                cache_name, directory = ('_lrn_models_nd', os.environ.get('VPR_LEARNED_DIR_NODRAFT')) if nodraft else ('_lrn_models', os.environ['VPR_LEARNED_DIR'])
                if not hasattr(self, cache_name):
                    setattr(self, cache_name, learned_live.load_artifacts(directory, horizon=int(os.environ.get('VPR_LEARNED_HORIZON', '4')), gpu_ahead=os.environ.get('VPR_LEARNED_GPU', '0') == '1'))
                models = getattr(self, cache_name)
                learned_live.install_class(e.scheduler, models[:2], models[2])
            adaptive.install(e.scheduler, config)
            if learned: learned_live.install_hook(e.scheduler, None if nodraft else self._lrn_observer)
            adaptive_setup = dict(policy=adaptive_policy, admission=config.admission, eviction_rule=e.scheduler.eviction_rule, margin=config.margin, cost_ratio=config.cost_ratio,
                                  victim_weight=config.victim_weight, lookahead=e.scheduler.lookahead, controller=config.controller)
        return dict(setup=setup, adaptive=adaptive_setup, carried_residents=len(e.cache.resident), capacity=e.cache.capacity, residency_file=residency.__file__,
                    predictor='dual' if dual else mode if mode in self._heads else None,
                    oracle=e.oracle_trace.diagnostics() if e.oracle_trace else None)


def _adaptive_diagnostics(self):
    from residency import adaptive
    e = self.model_runner.get_model()._residency_execution
    result = adaptive.diagnostics(e.scheduler)
    from baselines.policy import learned_live
    lrn = learned_live.diagnostics(e.scheduler)
    if lrn is not None:
        result = dict(result or {}, learned=dict(lrn, head_ns=getattr(getattr(self, '_lrn_observer', None), 'lrn_ns', None)))
    full = getattr(e.scheduler, 'full_trace', None)       # Belady modes: alignment/fallback/lookup-time evidence for this request
    if full is not None and full.mode == 'replay':
        result = dict(result or {}, full_trace=full.diagnostics())
    return result


CapacityWorker.adaptive_diagnostics = _adaptive_diagnostics


class LinkLogWorker(CapacityWorker):
    """Opt-in per-request timeline (diagnostic requests only, never the measured ones): a CUDA timing event on the
    transfer stream after every expert load and on the compute stream after every layer, plus host timestamps.
    Installed and removed at request boundaries; no caching decision changes (token IDs are checked as usual)."""
    def linklog_start(self):
        import torch
        from time import perf_counter_ns
        e = self.model_runner.get_model()._residency_execution
        b, s, c = e.cache.transfer_backend, e.scheduler, e.cache
        assert '_linklog' not in self.__dict__ and not any(k in o.__dict__ for o, k in ((b, 'load'), (s, 'prepare_layer'), (s, 'finish_layer')))
        loads, layers, events = [], [], []
        load, prepare, finish = b.load, s.prepare_layer, s.finish_layer

        def logged_load(key, origin, attribution, **kw):
            host = perf_counter_ns()
            handle = load(key, origin, attribution, **kw)
            event = torch.cuda.Event(enable_timing=True); event.record(b.transfer_stream)
            events.append(event)
            loads.append((c.tracker.pass_id, key[0], s.current if s.active else -1, origin == 'speculative', host, perf_counter_ns()))
            return handle

        def logged_prepare(layer_id):
            layers.append([c.tracker.pass_id, layer_id, perf_counter_ns(), 0, None, len(loads)])
            return prepare(layer_id)

        def logged_finish(layer_id):
            # Recorded before finish_layer issues prefetches for later layers: the layer's own kernel is already enqueued.
            event = torch.cuda.Event(enable_timing=True); event.record(b.compute_stream)
            row = layers[-1]; assert row[1] == layer_id
            row[4] = event
            result = finish(layer_id)
            row[3] = perf_counter_ns()
            return result

        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True); start.record(b.transfer_stream)
        self._linklog = dict(loads=loads, layers=layers, events=events, start=start, host0=perf_counter_ns(), objects=(b, s))
        b.load, s.prepare_layer, s.finish_layer = logged_load, logged_prepare, logged_finish
        return True

    def linklog_report(self):
        import torch
        log = self.__dict__.pop('_linklog'); b, s = log['objects']
        del b.load, s.prepare_layer, s.finish_layer
        torch.cuda.synchronize()
        start, host0 = log['start'], log['host0']
        ms = lambda ns: round((ns - host0) / 1e6, 3)
        loads, layers = log['loads'], log['layers']
        return dict(
            load_done_ms=[round(start.elapsed_time(e), 3) for e in log['events']],      # GPU clock, since the start marker
            load_pass=[r[0] for r in loads], load_layer=[r[1] for r in loads], load_running_layer=[r[2] for r in loads],
            load_speculative=[int(r[3]) for r in loads], load_submit_ms=[ms(r[4]) for r in loads], load_submitted_ms=[ms(r[5]) for r in loads],
            layer_pass=[r[0] for r in layers], layer_id=[r[1] for r in layers], layer_prepare_ms=[ms(r[2]) for r in layers],
            layer_finish_ms=[ms(r[3]) for r in layers], layer_done_ms=[round(start.elapsed_time(r[4]), 3) for r in layers],
            layer_loads_before=[r[5] for r in layers])


class TimelineWorker(LinkLogWorker):
    """step34: opt-in per-request timeline, version 2 (diagnostic requests only, never the measured ones).
    Per expert load: its key, whether it is a prefetch, host submission time, GPU completion time (a CUDA timing event
    on the transfer stream), the host time of its first use and of its eviction, and whether a prefetch evicted it.
    Per layer: host times around prepare_layer and finish_layer and the GPU completion of the layer's kernel.
    Per demand group (ensure_experts call): host times, and the last-submitted load among the experts the group needs
    (the transfer stream is FIFO, so the group cannot run before that load has completed).
    Hooks are instance attributes installed and removed at request boundaries; no caching decision changes."""
    def timeline_start(self):
        import torch
        from time import perf_counter_ns as now
        e = self.model_runner.get_model()._residency_execution
        b, s, c = e.cache.transfer_backend, e.scheduler, e.cache
        t = c.tracker
        hooks = ((b, 'load'), (s, 'prepare_layer'), (s, 'ensure_experts'), (s, 'finish_layer'), (t, 'demand'), (t, 'evict'))
        # An installed adaptive policy (residency/adaptive.py) patches ensure_experts on the instance: wrap that patched method
        # and put it back afterwards (timeline_report) instead of deleting it.
        prior = {k: o.__dict__[k] for o, k in hooks if k in o.__dict__}
        assert set(prior) <= ({'ensure_experts'} if '_ad' in s.__dict__ else set()), f'unexpected instance hooks {set(prior)}'
        assert '_timeline' not in self.__dict__ and '_linklog' not in self.__dict__
        assert not c.resident, 'timeline requests start from an empty cache'
        loads, events, last, layers, groups = [], [], {}, [], []
        load, prepare, ensure, finish, demand, evict = b.load, s.prepare_layer, s.ensure_experts, s.finish_layer, t.demand, t.evict

        def logged_load(key, origin, attribution, **kw):
            host = now()
            handle = load(key, origin, attribution, **kw)
            event = torch.cuda.Event(enable_timing=True); event.record(b.transfer_stream)
            events.append(event)
            last[key] = len(loads)
            # pass, layer, expert, running layer, prefetch, submit start, submit end, first use, eviction, evicted by a prefetch
            loads.append([t.pass_id, key[0], key[1], s.current if s.active else -1, int(origin == 'speculative'), host, now(), 0, 0, -1])
            return handle

        def logged_demand(key):
            i = last.get(key)
            if i is not None and not loads[i][7]: loads[i][7] = now()
            return demand(key)

        def logged_evict(key, initiator):
            i = last.pop(key, None)
            if i is not None:
                loads[i][8] = now(); loads[i][9] = int(initiator.get('origin') == 'speculative')
            return evict(key, initiator)

        def logged_prepare(layer_id):
            row = [t.pass_id, layer_id, now(), 0, 0, 0, None]      # pass, layer, prepare start/end, finish start/end, kernel event
            layers.append(row)
            result = prepare(layer_id)
            row[3] = now()
            return result

        def logged_ensure(layer_id, actual_expert_ids):
            ids = list(actual_expert_ids); before = len(loads); start = now()
            result = ensure(layer_id, ids)
            end = now()
            need = max((last.get((layer_id, int(x)), -1) for x in ids), default=-1)
            groups.append((t.pass_id, layer_id, start, end, need, len(ids), before, len(loads)))
            return result

        def logged_finish(layer_id):
            # Recorded before finish_layer issues prefetches for later layers: the layer's own kernel is already enqueued.
            event = torch.cuda.Event(enable_timing=True); event.record(b.compute_stream)
            row = layers[-1]; assert row[1] == layer_id and row[6] is None
            row[6] = event; row[4] = now()
            result = finish(layer_id)
            row[5] = now()
            return result

        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True); start.record(b.transfer_stream)
        self._timeline = dict(loads=loads, layers=layers, groups=groups, events=events, start=start, host0=now(), hooks=hooks, backend=b, prior=prior)
        b.load, s.prepare_layer, s.ensure_experts, s.finish_layer, t.demand, t.evict = logged_load, logged_prepare, logged_ensure, logged_finish, logged_demand, logged_evict
        return True

    def timeline_report(self, path):
        import numpy as np, torch
        from time import perf_counter_ns as now
        log = self.__dict__.pop('_timeline'); b = log['backend']
        for o, k in log['hooks']:
            delattr(o, k)
            if k in log['prior']: setattr(o, k, log['prior'][k])      # restore an adaptive patch that was wrapped
        torch.cuda.synchronize()
        end = torch.cuda.Event(enable_timing=True); end.record(b.transfer_stream)
        torch.cuda.synchronize(); host1 = now()
        start, host0 = log['start'], log['host0']
        loads, layers, groups = log['loads'], log['layers'], log['groups']
        ms = lambda values: np.array([(v - host0) / 1e6 if v else np.nan for v in values], dtype=np.float64)
        col = lambda rows, i: np.array([r[i] for r in rows], dtype=np.int32)
        assert all(r[6] is not None for r in layers)
        data = dict(
            load_pass=col(loads, 0), load_layer=col(loads, 1), load_expert=col(loads, 2), load_running_layer=col(loads, 3), load_prefetch=col(loads, 4),
            load_submit_ms=ms(r[5] for r in loads), load_submitted_ms=ms(r[6] for r in loads), load_first_use_ms=ms(r[7] for r in loads),
            load_evict_ms=ms(r[8] for r in loads), load_evicted_by_prefetch=col(loads, 9),
            load_done_ms=np.array([start.elapsed_time(e) for e in log['events']], dtype=np.float64),     # GPU clock, since the start marker
            layer_pass=col(layers, 0), layer_id=col(layers, 1), layer_prepare_ms=ms(r[2] for r in layers), layer_prepared_ms=ms(r[3] for r in layers),
            layer_finish_ms=ms(r[4] for r in layers), layer_finished_ms=ms(r[5] for r in layers),
            layer_kernel_done_ms=np.array([start.elapsed_time(r[6]) for r in layers], dtype=np.float64),
            group_pass=col(groups, 0), group_layer=col(groups, 1), group_start_ms=ms(r[2] for r in groups), group_end_ms=ms(r[3] for r in groups),
            group_need=col(groups, 4), group_keys=col(groups, 5), group_loads_before=col(groups, 6), group_loads_after=col(groups, 7),
            host_span_ms=np.float64((host1 - host0) / 1e6), gpu_span_ms=np.float64(start.elapsed_time(end)))
        np.savez_compressed(path, **data)
        return dict(file=Path(path).name, loads=len(loads), prefetches=int(data['load_prefetch'].sum()), layers=len(layers), groups=len(groups),
                    host_span_ms=float(data['host_span_ms']), gpu_span_ms=float(data['gpu_span_ms']))

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''): h.update(block)
    return h.hexdigest()


def work(row):
    s = row['diagnostics']['measurement']['speculation']
    return tuple(s[k] for k in ('proposals', 'proposed_tokens', 'verifications', 'verified_tokens', 'accepted_tokens'))


def compact(row):
    """Drop per-slot listings that grow with cache size; all counters and timings are kept."""
    for holder, keys in ((row['start'].get('setup', {}), ('pointers',)),
                         (row['diagnostics']['transfer'], ('resident_keys',)),
                         (row['diagnostics']['transfer'].get('state') or {}, ('states',)),
                         (row['diagnostics']['measurement']['execution'], ('cache_pointers',)),
                         (row['diagnostics']['measurement']['execution'].get('async_lifecycle') or {}, ('states',)),
                         (row['diagnostics']['measurement']['execution'].get('load_lifecycle') or {}, ('residents', 'recent_events')),
                         (row['diagnostics']['measurement'].get('prediction') or {}, ('samples',))):
        for key in keys: holder.pop(key, None)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--slots', type=int, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--modes', default='demand,new_mlp,oracle')
    p.add_argument('--tokens', default='24,96')
    p.add_argument('--repeats', default='2,1', help='measured repetitions per token length')
    p.add_argument('--prompts', default='10,5', help='number of benchmark prompts per token length')
    p.add_argument('--gpu-memory-utilization', type=float, default=0.5)
    p.add_argument('--kv-cache-memory-bytes', type=int, default=None, help='fixed KV-cache size; needed for very large expert caches (overrides utilization-based sizing)')
    p.add_argument('--warm', action='store_true', help='per mode, run the prompts as one sequence without clearing the cache between requests')
    p.add_argument('--group-fastpath', action='store_true')
    p.add_argument('--gamma', type=int, default=2, help='speculative tokens per proposal (heads and oracle exist for 2 only); 0 = no speculation')
    p.add_argument('--plan-fast', action='store_true', help='VPR_PLAN_FAST=1: same prefetch decisions with less host work')
    p.add_argument('--lookahead', type=int, default=0, help='prefetch lookahead in layers (0 = the scheduler default of 4)')
    p.add_argument('--timeline', type=int, default=0, help='step34: after the measured requests, repeat this many prompts per mode with the version-2 timeline (timeline/<mode>__<prompt>.npz)')
    p.add_argument('--linklog', type=int, default=0, help='after the measured requests, repeat this many prompts per mode with the link timeline log (linklog.jsonl)')
    p.add_argument('--prompt-file', default=None, help='workload JSONL (id, prompt, split, category); default: the ten benchmark prompts')
    p.add_argument('--prompt-split', default='test')
    p.add_argument('--prompt-max-chars', type=int, default=900)
    p.add_argument("--async-remap", action="store_true")
    p.add_argument("--next-head-gpu", action="store_true", help="VPR_NEXT_HEAD_GPU=1: evaluate the next-pass head on the GPU")
    p.add_argument("--mlp-head-gpu", action="store_true", help="VPR_MLP_HEAD_GPU=1: evaluate the MLP head on the GPU")
    p.add_argument('--adaptive-file', default=None, help="JSON with 'policies': {name: AdaptiveConfig json}; enables modes 'head@name' (opt-in)")
    p.add_argument('--learned-dir', default=None, help="trained learned-eviction scorer (ahead.pkl, ran.pkl, prior_freq.npy, heads_fold*.npz); enables '+lrn' modes")
    p.add_argument('--learned-horizon', type=int, default=4)
    p.add_argument('--learned-dir-nodraft', default=None, help="scorer trained without draft features, for '+lrnnd' modes")
    p.add_argument('--learned-gpu', action='store_true', help='evaluate the pass-start (AHEAD) scorer on the GPU')
    p.add_argument('--eviction-rule', default='lru', choices=['lru', 'enu', 'enu_next'])
    p.add_argument('--eviction-decay', type=float, default=0.9)
    p.add_argument('--wait', action='store_true', help='demo: after the model loads, wait for Enter before running any request')
    p.add_argument('--page-slots', type=int, default=0, help='split the pool into pages of this many slots (0 = one pool)')
    a = p.parse_args()
    assert a.gamma == 2 or a.modes == 'demand', 'only demand mode is defined for other speculation depths'
    modes = a.modes.split(','); lengths = [int(x) for x in a.tokens.split(',')]
    repeats = [int(x) for x in a.repeats.split(',')]; counts = [int(x) for x in a.prompts.split(',')]
    assert all(('@' not in m) or a.adaptive_file for m in modes), "'head@policy' modes need --adaptive-file"
    assert len(lengths) == len(repeats) == len(counts) and all(m.partition('@')[0].split(':')[0].removesuffix('+g') in ('demand', 'oracle', 'oraclex', 'oraclexn', 'oraclebel', 'oraclexbel', 'next_ridge', 'dual', 'new_resid') or m.partition('@')[0].split(':')[0].removesuffix('+h') in HEADS for m in modes)
    out = a.out.resolve(); out.mkdir(parents=True, exist_ok=False)
    if a.timeline: (out / 'timeline').mkdir()
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): assert os.getenv(key) == '4'
    os.environ.update(VPR_TRACE_EXECUTION='0', VLLM_CPU_BACKED_EXPERTS='1',
        VLLM_CPU_EXPERT_CACHE_BYTES=str(a.slots * SLOT_BYTES), VLLM_RESIDENCY_TRANSFER_MODE='async', VLLM_RESIDENCY_ASYNC_METRICS='0',
        VLLM_RESIDENCY_PREFETCH_BUDGET='8', VLLM_RESIDENCY_PROPOSAL_IDENTITY='1', VLLM_RESIDENCY_GUIDED='0',
        VLLM_RESIDENCY_OBSERVE='0', VLLM_RESIDENCY_EVICTION_POLICY='default')
    if a.slots in (8, 16, 32, 64): os.environ['VLLM_CPU_EXPERT_CACHE_SLOTS'] = str(a.slots)
    else: os.environ.pop('VLLM_CPU_EXPERT_CACHE_SLOTS', None)
    assert a.page_slots == 0 or a.slots % a.page_slots == 0
    os.environ['VPR_EXPERT_PAGE_SLOTS'] = str(a.page_slots)
    os.environ['VPR_GROUP_FASTPATH'] = '1' if a.group_fastpath else '0'
    os.environ['VPR_ASYNC_REMAP'] = '1' if a.async_remap else '0'
    os.environ["VPR_PLAN_FAST"] = "1" if a.plan_fast else "0"
    os.environ["VPR_NEXT_HEAD_GPU"] = "1" if a.next_head_gpu else "0"
    os.environ["VPR_MLP_HEAD_GPU"] = "1" if a.mlp_head_gpu else "0"
    if a.lookahead: os.environ['VPR_PREFETCH_LOOKAHEAD'] = str(a.lookahead)
    else: os.environ.pop('VPR_PREFETCH_LOOKAHEAD', None)
    os.environ['VPR_EVICTION_RULE'] = a.eviction_rule; os.environ['VPR_EVICTION_DECAY'] = str(a.eviction_decay)
    for key in ('VLLM_RESIDENCY_ORACLE_RECORD', 'VLLM_RESIDENCY_ORACLE_REPLAY', 'CS2430_TRACE_DIR'): os.environ.pop(key, None)
    assert all(not m.endswith('+lrnnd') for m in modes) or a.learned_dir_nodraft, "'+lrnnd' modes need --learned-dir-nodraft"
    if a.learned_dir_nodraft: os.environ['VPR_LEARNED_DIR_NODRAFT'] = str(Path(a.learned_dir_nodraft).resolve())
    assert all(not (m.endswith('+lrn') or m.endswith('+lrnnd')) for m in modes) or (a.learned_dir and a.adaptive_file and a.eviction_rule == 'enu'), "'+lrn' modes need --learned-dir, --adaptive-file and --eviction-rule enu"
    if a.learned_dir: os.environ['VPR_LEARNED_DIR'] = str(Path(a.learned_dir).resolve()); os.environ['VPR_LEARNED_HORIZON'] = str(a.learned_horizon); os.environ['VPR_LEARNED_GPU'] = '1' if a.learned_gpu else '0'
    else: os.environ.pop('VPR_LEARNED_DIR', None)
    if a.adaptive_file: os.environ['VPR_ADAPTIVE_FILE'] = str(Path(a.adaptive_file).resolve())
    else: os.environ.pop('VPR_ADAPTIVE_FILE', None)
    import residency
    root = Path(residency.__file__).resolve().parents[1]
    git = lambda *args: subprocess.run(['git', '-C', str(root), *args], capture_output=True, text=True).stdout
    bases = {m.partition('@')[0].split(':')[0].removesuffix('+h').removesuffix('+g') for m in modes}
    if 'dual' in bases: bases |= {'new_mlp', 'next_ridge'}
    artifacts = {m: dict(path=str(Path(HEADS[m]).resolve()), sha256=sha(HEADS[m])) for m in sorted(bases) if m in HEADS}
    if 'next_ridge' in bases: artifacts['next_ridge'] = dict(path=str(Path(NEXT_HEAD).resolve()), sha256=sha(NEXT_HEAD))
    prompts = [dict(id=f'system_20261106_{i:02d}', category=kind, prompt=text) for i, (kind, text) in enumerate(PROMPTS)]
    prompt_source = None
    if a.prompt_file:
        # Deterministic evenly spaced sample of one split, sorted by ID (no model-dependent selection).
        pool = sorted((r for r in map(json.loads, open(a.prompt_file)) if r['split'] == a.prompt_split and len(r['prompt']) <= a.prompt_max_chars), key=lambda r: r['id'])
        want = max(counts); stride = max(1, len(pool) // want)
        prompts = [dict(id=r['id'], category=r['category'], prompt=r['prompt']) for r in pool[::stride][:want]]
        assert len(prompts) == want
        prompt_source = dict(file=a.prompt_file, sha256=sha(a.prompt_file), split=a.prompt_split, max_chars=a.prompt_max_chars, pool=len(pool), ids=[q['id'] for q in prompts])
    midterm = {}
    if Path(MIDTERM).exists():
        for line in open(MIDTERM):
            r = json.loads(line); midterm.setdefault(r['prompt_id'], r['token_ids'])
    config = dict(protocol="bottleneck-capacity-v1", next_head_gpu=a.next_head_gpu, mlp_head_gpu=a.mlp_head_gpu, prompt_source=prompt_source, group_fastpath=a.group_fastpath, async_remap=a.async_remap, eviction_rule=a.eviction_rule, eviction_decay=a.eviction_decay if a.eviction_rule != 'lru' else None, warm_sequence=a.warm, page_slots=a.page_slots, pages=a.slots // a.page_slots if a.page_slots else 1, slots=a.slots, cache_bytes=a.slots * SLOT_BYTES, modes=modes, token_lengths=lengths,
                  repeats=repeats, prompt_counts=counts, cache_state='cold before each request', gamma=a.gamma, relaxed_speculation_check=os.getenv('VPR_RELAX_SPECULATION_CHECK') == '1', linklog_prompts=a.linklog, timeline_prompts=a.timeline, plan_fast=a.plan_fast, lookahead=a.lookahead or None, seed=2430, threads=4,
                  gpu_memory_utilization=a.gpu_memory_utilization, kv_cache_memory_bytes=a.kv_cache_memory_bytes, residency_file=residency.__file__, source_root=str(root),
                  source_head=git('rev-parse', 'HEAD').strip(), source_diff_sha256=hashlib.sha256(git('diff', '--', 'residency').encode()).hexdigest(),
                  source_diff_stat=git('diff', '--stat', '--', 'residency'), script_sha256=sha(__file__), artifacts=artifacts, adaptive_file=dict(path=a.adaptive_file, sha256=sha(a.adaptive_file)) if a.adaptive_file else None,
                  midterm_reference_prompts=len(midterm), argv=sys.argv)
    (out / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    from residency.performance_eval import request
    started = time.perf_counter(); llm = None
    try:
        llm = LLM(model='models/qwen3-target', dtype='bfloat16', enforce_eager=True, max_num_seqs=1,
                  max_model_len=512, max_num_batched_tokens=512, gpu_memory_utilization=a.gpu_memory_utilization, async_scheduling=False,
                  **({'kv_cache_memory_bytes': a.kv_cache_memory_bytes} if a.kv_cache_memory_bytes else {}),
                  enable_prefix_caching=False, kernel_config={'moe_backend': 'triton'}, seed=2430,
                  speculative_config=dict(method='eagle3', model='models/eagle3-draft', num_speculative_tokens=a.gamma, enable_adaptive_verification=False) if a.gamma else None,
                  worker_extension_cls='capacity_experiment.TimelineWorker')
        startup = time.perf_counter() - started
        print('STARTUP_SECONDS', round(startup, 1), flush=True)
        if a.wait:
            input('\n=== Model loaded. Press Enter to start the requests. ===\n')
            print('REQUESTS_START', flush=True)

        def execute(mode, prompt, length, kind, repeat, path, reference=None, preserve=False):
            params = SamplingParams(temperature=0, max_tokens=length, ignore_eos=True, seed=2430, output_kind=RequestOutputKind.CUMULATIVE)
            start = llm.llm_engine.collective_rpc('set_capacity_mode', args=(mode, str(path), artifacts, preserve))[0]
            assert start['capacity'] == a.slots, start['capacity']
            if kind == 'linklog': llm.llm_engine.collective_rpc('linklog_start')
            if kind == 'timeline': llm.llm_engine.collective_rpc('timeline_start')
            response, timing = request(llm, prompt['prompt'], params)
            timeline = None
            if kind == 'timeline':
                name = re.sub('[^A-Za-z0-9_.+-]', '_', mode) + '__' + prompt['id'] + f'__tokens{length}.npz'
                timeline = llm.llm_engine.collective_rpc('timeline_report', args=(str(out / 'timeline' / name),))[0]
            if kind == 'linklog':
                link = llm.llm_engine.collective_rpc('linklog_report')[0]
                with (out / 'linklog.jsonl').open('a') as f: f.write(json.dumps(dict(mode=mode, prompt_id=prompt['id'], max_tokens=length, latency_ms=timing['request_latency_ms'], **link)) + '\n')
            row = dict(mode=mode, slots=a.slots, prompt_id=prompt['id'], max_tokens=length, kind=kind, repeat=repeat, timing=timing,
                       token_ids=list(response.outputs[0].token_ids), text=response.outputs[0].text, start=start,
                       cache_state='warm' if preserve else 'cold')
            if timeline is not None: row['timeline'] = timeline
            row['diagnostics'] = llm.llm_engine.collective_rpc('system_diagnostics')[0]
            if '@' in mode or 'bel' in mode: row['adaptive'] = llm.llm_engine.collective_rpc('adaptive_diagnostics')[0]
            ft = (row.get('adaptive') or {}).get('full_trace')
            if ft is not None:       # a Belady row is only valid if the whole request was replayed with the future known
                row['belady_ok'] = ft['misaligned'] == 0 and ft['fallbacks'] == 0 and ft['calls_replayed'] == ft['calls_recorded']
                if not row['belady_ok']: print('WARNING: Belady row not pure (misaligned/fallback/short replay):', ft, flush=True)
            e = row['diagnostics']['measurement']['execution']
            audit_accounting(e, e['expert_slot_bytes'])
            assert e['cache_capacity'] == a.slots and e['peak_occupancy'] <= a.slots and e['transfer_mode'] == 'async'
            assert e['lifecycle']['resets'] == 0 and not e['async_lifecycle']['pending'] and not e['async_lifecycle']['readers']
            assert len(row['token_ids']) == timing['output_tokens'] == length
            assert row['diagnostics']['measurement']['layers'] == list(range(48))
            if reference is not None:
                assert row['token_ids'] == reference['token_ids'], 'Generation differs from reference'
                assert work(row) == reference['work'], 'Speculative work differs from reference'
            if length == 24 and prompt['id'] in midterm:
                assert row['token_ids'] == midterm[prompt['id']], 'Generation differs from the saved midterm benchmark'
            row['matches_midterm_tokens'] = (length == 24 and prompt['id'] in midterm) or None
            compact(row)
            with (out / 'requests.jsonl').open('a') as f: f.write(json.dumps(row) + '\n')
            print(a.slots, mode, kind, length, prompt['id'], repeat, round(timing['request_latency_ms'], 1), 'ms',
                  'loads', e['cache_loads'], 'hits', e['cache_hits'], flush=True)
            return row

        measured = []
        for length, reps, count in zip(lengths, repeats, counts):
            chosen = prompts[:count]; references = {}; traces = {}
            trace_dir = out / 'oracle_references' / f'tokens{length}'; trace_dir.mkdir(parents=True)
            for prompt in chosen:
                if bases & {'oracle', 'oraclex', 'oraclexn', 'oraclebel', 'oraclexbel'}:
                    path = trace_dir / (prompt['id'] + '.jsonl')
                    row = execute('record', prompt, length, 'reference', -1, path)
                else:
                    path = out / 'unused'
                    row = execute('demand', prompt, length, 'reference', -1, path)
                traces[prompt['id']] = path; references[prompt['id']] = dict(token_ids=row['token_ids'], work=work(row))
            for mode in modes:
                execute(mode, chosen[0], length, 'warmup', -1, traces[chosen[0]['id']], references[chosen[0]['id']])
            if a.warm:
                for repeat in range(reps):
                    for mi, mode in enumerate(modes):
                        sequence = chosen[repeat:] + chosen[:repeat]
                        for pi, prompt in enumerate(sequence):
                            row = execute(mode, prompt, length, 'measured', repeat, traces[prompt['id']], references[prompt['id']], preserve=pi > 0)
                            row['sequence_index'] = pi; measured.append(row)
                            with (out / 'measured.jsonl').open('a') as f: f.write(json.dumps(row) + '\n')
            for repeat in range(0 if a.warm else reps):
                for pi, prompt in enumerate(chosen):
                    offset = (pi + len(chosen) * repeat) % len(modes); order = modes[offset:] + modes[:offset]
                    if repeat % 2: order.reverse()
                    for mode in order:
                        row = execute(mode, prompt, length, 'measured', repeat, traces[prompt['id']], references[prompt['id']])
                        measured.append(row)
                        with (out / 'measured.jsonl').open('a') as f: f.write(json.dumps(row) + '\n')
            for prompt in chosen[:a.linklog]:
                for mode in modes:
                    execute(mode, prompt, length, 'linklog', -1, traces[prompt['id']], references[prompt['id']])
            for pi, prompt in enumerate(chosen[:a.timeline]):
                offset = pi % len(modes)
                for mode in modes[offset:] + modes[:offset]:
                    execute(mode, prompt, length, 'timeline', -1, traces[prompt['id']], references[prompt['id']])
        summary = {}
        for length in lengths:
            for mode in modes:
                rows = [r for r in measured if r['mode'] == mode and r['max_tokens'] == length]
                if not rows: continue
                ex = lambda r: r['diagnostics']['measurement']['execution']
                mean = lambda f: statistics.mean(f(r) for r in rows)
                summary[f'{mode}@{length}'] = dict(n=len(rows),
                    median_latency_ms=statistics.median(r['timing']['request_latency_ms'] for r in rows),
                    mean_latency_ms=mean(lambda r: r['timing']['request_latency_ms']), mean_ttft_ms=mean(lambda r: r['timing']['ttft_ms']),
                    mean_ms_per_token_after_first=mean(lambda r: r['timing']['amortized_decode_ms_per_token_after_first']),
                    mean_loads=mean(lambda r: ex(r)['cache_loads']), mean_hits=mean(lambda r: ex(r)['cache_hits']),
                    mean_misses=mean(lambda r: ex(r)['cache_misses']), mean_speculative_loads=mean(lambda r: ex(r)['scheduler']['speculative_loads']),
                    mean_h2d_GB=mean(lambda r: ex(r)['cache_loads'] * SLOT_BYTES / 1e9),
                    prompt_medians={pid: statistics.median(r['timing']['request_latency_ms'] for r in rows if r['prompt_id'] == pid)
                                    for pid in sorted({r['prompt_id'] for r in rows})})
        (out / 'summary.json').write_text(json.dumps(dict(config=config, startup_seconds=startup, summary=summary), indent=2) + '\n')
        (out / 'complete.json').write_text(json.dumps(dict(passed=True, measured=len(measured), wall_seconds=time.perf_counter() - started)) + '\n')
        print('COMPLETE', len(measured), 'measured requests', flush=True)
    except BaseException:
        (out / 'failure.json').write_text(json.dumps(dict(traceback=traceback.format_exc())) + '\n'); raise
    finally:
        if llm is not None: llm.llm_engine.engine_core.shutdown()


if __name__ == '__main__':
    main()
