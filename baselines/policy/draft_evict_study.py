"""Replay study: does draft information help the ENU eviction rule? (CPU, validation split; test only for frozen specs.)

All policies are replayed with the live scheduler code (`baselines.policy.draft_evict.DraftEvictScheduler`) on recorded routing.
Time is the fitted midterm cost model, as in `baselines.policy.replay`. Variants (spec name -> meaning):
  demand                      LRU, no prediction            enu            ENU eviction, no prediction
  ours                        calibrated admission (v=0.1, 1-layer window) + ENU  (the deployed policy)
  <base>+q_hist               q from a logistic combiner of history only (control: no draft information)
  <base>+q_next               q from the next-pass ridge head combined with the history
  <base>+p_cur                p = calibrated current-pass head probability for layers still to run
  <base>+p_stack              p = logistic stack of that probability with the use history
  <base>+p_cur(kN)            p only for the next N layers
  <base>+prot(tau,kN)         never evict a key expected (p > tau) in the next N layers
with <base> = enu (demand loading) or ours (with admission); parts combine, e.g. ours+p_stack+q_next.

  .venv/bin/python -m baselines.policy.draft_evict_study --suite explore --output experiments/draft_evict_v1/explore
"""
import argparse
import json
import multiprocessing
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from baselines.spice.evaluate import DATASET, evaluation_rows, sha256, write_csv, write_json
from baselines.spice.predictors import occurrence_scores
from baselines.spice.simulate import simulate
from dataset_utils import load_dataset, request_segments, split_masks
from residency.adaptive import AdaptiveConfig

from .draft_evict import DraftEvictScheduler
from .fit import cross_fit_folds, fit_calibrator, fit_reuse_table
from .next_pass import fit_logistic, history_features, standardize
from .replay import cost_ratio, head_scores

_S = {}


def parse(name):
    """Spec name -> dict. Grammar: base ('demand'|'enu'|'ours') followed by '+part' items."""
    parts = name.split('+')
    base = parts[0]
    if base not in ('demand', 'enu', 'ours'):
        raise ValueError(name)
    spec = dict(admit=base == 'ours', enu=base != 'demand', p=None, p_window=None, q=None, protect=None, qmix=False, lrn=False, blend=None, horizon=None, lrnadm=False)
    for part in parts[1:]:
        if part == 'q_hist': spec['q'] = 'history_only'
        elif part == 'q_next': spec['q'] = 'next_head'
        elif part == 'q_nexthead_only': spec['q'] = 'next_head_only'
        elif part == 'q_orc': spec['q'] = 'oracle'
        elif part == 'qmix': spec['qmix'] = True
        elif part == 'lrnadm': spec['lrnadm'] = True
        elif part == 'lrn': spec['lrn'] = True
        elif (m := re.fullmatch(r'lrnh\((\d+)\)', part)): spec['lrn'] = True; spec['horizon'] = int(m.group(1))
        elif (m := re.fullmatch(r'lrnblend\(([\d.]+)\)', part)): spec['lrn'] = True; spec['blend'] = float(m.group(1))
        elif (m := re.fullmatch(r'p_(cur|stack|orc)(?:\(k(\d+)\))?', part)):
            spec['p'] = m.group(1); spec['p_window'] = int(m.group(2)) if m.group(2) else None
        elif (m := re.fullmatch(r'prot\(([\d.]+),k(\d+)\)', part)):
            spec['protect'] = (float(m.group(1)), int(m.group(2))); spec['p'] = spec['p'] or 'cur'
        else:
            raise ValueError(name)
    return spec


SUITES = {
    'explore': ['demand', 'enu', 'ours',
                'enu+q_hist', 'enu+q_next', 'enu+p_cur', 'enu+p_stack', 'enu+p_cur(k4)', 'enu+p_stack(k4)',
                'enu+p_stack+q_next', 'enu+prot(0.5,k4)',
                'ours+q_hist', 'ours+q_next', 'ours+p_cur', 'ours+p_stack', 'ours+p_stack+q_next'],
}


def _job(label, capacity):
    import torch
    torch.set_num_threads(1)
    s = _S; spec = parse(label)
    adaptive = None
    if spec['admit']:
        from residency.adaptive import Calibrator
        identity = Calibrator([0.0, 1.0], [0.0, 1.0])      # learned admission: the scorer already outputs probabilities
        make = lambda fold: AdaptiveConfig(identity if spec['lrnadm'] else s['calibrators'][fold], s['reuse'], cost_ratio=cost_ratio(capacity), margin=0.0,
                                           victim_weight=0.1, lookahead=1, controller=None, name=label)
        adaptive = lambda index: make(s['fold'][index])
    if spec['lrn']:
        return _learned_job(label, capacity, spec, adaptive)
    qw = (np.array([0.0, 1.0, 0.0, 0.0, 0.0]) if spec['q'] == 'oracle' else s['combiners'][spec['q']]) if spec['q'] else None
    p_arr = {'cur': s['P_cur'], 'stack': s['P_stack'], 'orc': s['P_orc']}.get(spec['p'])
    s_next = s['S_orc'] if spec['q'] == 'oracle' else s['S_next'] if spec['q'] in ('next_head', 'next_head_only') else None

    def setup(sched, index):
        sched.configure(q_weights=qw, p_window=spec['p_window'], protect=spec['protect'], qmix=spec['qmix'])

    def pre_pass(sched, row):
        sched.set_pass_inputs(None if p_arr is None else p_arr[row], None if s_next is None else s_next[row])

    start = time.perf_counter()
    r = simulate(s['routing'], s['segments'], capacity=capacity, per_segment=True,
                 pass_scores=s['scores'] if spec['admit'] else None, lookahead=4, predicted_per_layer=8, adaptive=adaptive,
                 eviction_rule='enu' if spec['enu'] else None, scheduler_cls=DraftEvictScheduler if spec['enu'] else None,
                 setup=setup if spec['enu'] else None, pre_pass=pre_pass if spec['enu'] else None)
    return dict(policy=label, seconds=time.perf_counter() - start, **r)


def load_model(path):
    """Unpickle a scorer; classes pickled from a `python -m` run carry the module name __main__."""
    import importlib, pickle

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


def _learned_job(label, capacity, spec, adaptive):
    from threadpoolctl import threadpool_limits
    from .learned_evict import LearnedEvictScheduler
    s = _S
    import copy
    models = {k: copy.copy(v) for k, v in s['lrn_models'].items()}
    if spec['horizon'] is not None:
        for m in models.values():
            m.horizon = spec['horizon']
    def setup(sched, index):
        sched.configure_learned((models['ahead'], models['ran']), s['lrn_prior'], blend=spec['blend'], version='v2' if s['lrn_version'] == 'tower' else s['lrn_version'], learned_admission=spec['lrnadm'])
    def pre_pass(sched, row):
        sched.set_pass_inputs(s['L_cur'][row], s['L_next'][row], s['L_topic'][row] if s['L_topic'] is not None else None,
                              draft=s['X_eval'][row].reshape(-1) if s['lrn_version'] == 'tower' else None)
    start = time.perf_counter()
    with threadpool_limits(1):
        r = simulate(s['routing'], s['segments'], capacity=capacity, per_segment=True,
                     pass_scores=s['scores'] if spec['admit'] else None, lookahead=4, predicted_per_layer=8, adaptive=adaptive,
                     eviction_rule='enu', scheduler_cls=LearnedEvictScheduler, setup=setup, pre_pass=pre_pass)
    return dict(policy=label, seconds=time.perf_counter() - start, **r)


def logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6); return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', type=Path, default=Path(DATASET)); ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--suite', default='explore'); ap.add_argument('--policies', default=None)
    ap.add_argument('--split', choices=['validation', 'test'], default='validation')
    ap.add_argument('--capacities', default='123,492,983'); ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--limit-requests', type=int, default=0)
    ap.add_argument('--learned', type=Path, default=Path('experiments/draft_evict_v1/learned'))
    ap.add_argument('--next-head', type=Path, default=Path('experiments/draft_evict_v1/next_head_v2'))
    args = ap.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f'Refusing to overwrite {args.output}')
    if args.split == 'test' and not args.policies:
        ap.error('--split test needs an explicit frozen --policies list')
    data = load_dataset(args.dataset)
    train, evaluation = split_masks(data, args.split)
    rows, segments = evaluation_rows(data, evaluation, args.limit_requests)
    routing = data['routing'][rows]; occ = occurrence_scores(routing) > 0
    labels = data['Y'][rows].astype(bool)
    scores = head_scores('residual', data['X'][rows])
    train_rows = np.flatnonzero(train); local = {int(g): i for i, g in enumerate(train_rows)}
    train_segments = [[local[int(g)] for g in sg] for sg in request_segments(data, train)]
    reuse, _ = fit_reuse_table(data['routing'][train_rows], train_segments)
    # current-pass calibration: cross-fitted over validation requests; for test, one calibrator fitted on all validation passes
    if args.split == 'validation':
        fold = cross_fit_folds(segments, 2); row_fold = np.zeros(len(rows), int)
        for f, sg in zip(fold, segments): row_fold[sg] = f
        calibrators = [fit_calibrator(scores, labels, np.flatnonzero(row_fold != k)) for k in range(2)]
    else:
        _, val_eval = split_masks(data, 'validation'); val_rows, val_segments = evaluation_rows(data, val_eval, 0)
        val_scores = head_scores('residual', data['X'][val_rows])
        calibrators = [fit_calibrator(val_scores, data['Y'][val_rows].astype(bool))]
        fold = np.zeros(len(segments), int); row_fold = np.zeros(len(rows), int)
    n = len(rows)
    P_cur = np.empty((n, 48 * 128), np.float32)
    for k, cal in enumerate(calibrators):
        sel = np.flatnonzero(row_fold == k); P_cur[sel] = cal(scores[sel]).reshape(len(sel), -1)
    rate, last = history_features(occ, segments)
    # stacked p: logistic of [1, logit(p_cur), rate, used_last]; cross-fitted like the calibrators
    logit = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    feats = lambda sel: np.stack([np.ones((len(sel), 48 * 128), np.float32), logit(P_cur[sel]), rate[sel], last[sel]], -1).reshape(-1, 4)
    rng = np.random.default_rng(2430)
    def fit_stack(sel):
        pick = rng.choice(sel, size=min(1200, len(sel)), replace=False)
        return fit_logistic(feats(pick), occ[pick].reshape(-1), [0, 1, 2, 3])
    P_stack = np.empty_like(P_cur); stack_w = []
    if args.split == 'test':          # stacking weights come from VALIDATION passes only (never from the test labels)
        v_occ = occurrence_scores(data['routing'][val_rows]) > 0
        v_P = calibrators[0](val_scores).reshape(len(val_rows), -1).astype(np.float32)
        v_rate, v_last = history_features(v_occ, val_segments)
        pick_v = np.random.default_rng(2430).choice(len(val_rows), size=min(1200, len(val_rows)), replace=False)
        fv = np.stack([np.ones((len(pick_v), 48 * 128), np.float32), logit(v_P[pick_v]), v_rate[pick_v], v_last[pick_v]], -1).reshape(-1, 4)
        w_test = fit_logistic(fv, v_occ[pick_v].reshape(-1), [0, 1, 2, 3])
    for k in range(len(calibrators)):
        if args.split == 'test':
            w = w_test
        else:
            w = fit_stack(np.flatnonzero(row_fold != k))
        stack_w.append(w.tolist())
        sel = np.flatnonzero(row_fold == k)
        for i in range(0, len(sel), 256):
            chunk = sel[i:i + 256]; P_stack[chunk] = (1 / (1 + np.exp(-(feats(chunk) @ w)))).reshape(len(chunk), -1)
    # next-pass head scores
    with np.load(args.next_head / 'next_head.npz') as d:
        mean, std, W, ybar = (d[k] for k in ('mean', 'std', 'W', 'ybar'))
    S_next = (standardize(data['X'][rows], mean, std) @ W + ybar).astype(np.float32)
    combiners = {k: np.asarray(v) for k, v in json.loads((args.next_head / 'combiners.json').read_text())['weights'].items()}
    # offline signal quality (passes with a successor in the request; label = use in that pass)
    now = np.concatenate([sg[:-1] for sg in segments]); nxt = np.concatenate([sg[1:] for sg in segments])
    yq = occ[nxt].reshape(len(nxt), -1); yp = occ.reshape(n, -1)
    sig = lambda z: 1 / (1 + np.exp(-z))
    q_of = lambda w, use_s: sig(w[0] + (w[1] * S_next[now] if use_s else 0) + w[2] * occ[now].reshape(len(now), -1) + w[3] * rate[now] + w[4] * last[now])
    quality = dict(
        p_logloss=dict(rate=logloss(rate, yp), p_cur=logloss(P_cur, yp), p_stack=logloss(P_stack, yp)),
        q_logloss=dict(rate=logloss(rate[now], yq), history_only=logloss(q_of(combiners['history_only'], False), yq),
                       next_head=logloss(q_of(combiners['next_head'], True), yq)))
    print('offline signal quality', json.dumps(quality), flush=True)
    specs = SUITES.get(args.suite, [])
    if args.policies:
        specs = [x for x in args.policies.split(';') if x]
    if 'demand' not in specs: specs = ['demand'] + list(specs)
    for sname in specs: parse(sname)
    # oracle diagnostics (upper bounds, not deployable): exact use in this pass / next pass of the same request
    P_orc = occ.reshape(n, -1).astype(np.float32)
    S_orc = np.full((n, 48 * 128), -30.0, np.float32)
    S_orc[now] = np.where(occ[nxt].reshape(len(nxt), -1), 30.0, -30.0)
    _S.update(P_orc=P_orc, S_orc=S_orc, routing=routing, segments=segments, scores=scores, calibrators=calibrators, reuse=reuse, fold=fold,
              P_cur=P_cur, P_stack=P_stack, S_next=S_next, combiners=combiners)
    if any(parse(x)['lrn'] for x in specs):
        import pickle
        _S['lrn_models'] = {k: load_model(args.learned / f'{k}.pkl') for k in ('ahead', 'ran')}
        _S['lrn_prior'] = np.load(args.learned / 'prior_freq.npy')
        _S['lrn_version'] = json.loads((args.learned / 'config.json').read_text()).get('version', 'v1')
        tower = _S['lrn_version'] == 'tower'
        heads = [] if tower else [np.load(args.learned / f'heads_fold{k}.npz') for k in range(4)]
        Xe = data['X'][rows]; L_cur = np.zeros((n, 48 * 128), np.float32); L_next = np.zeros((n, 48 * 128), np.float32)
        L_topic = np.zeros((n, 48 * 128), np.float32) if _S['lrn_version'] == 'v2' else None
        if tower:
            Xe = np.asarray(Xe)
            L_cur = L_next = np.zeros((1, 48 * 128), np.float32)
            L_cur = np.broadcast_to(L_cur, (n, 48 * 128)); L_next = L_cur
        _S['X_eval'] = Xe
        for h in heads:               # serving scores: mean over the four fold heads
            for i in range(0, n, 2048):
                sc = standardize(Xe[i:i + 2048], h['mean'], h['std']) @ h['W'] + h['ybar']
                L_cur[i:i + 2048] += sc[:, :6144] / len(heads); L_next[i:i + 2048] += sc[:, 6144:] / len(heads)
            if L_topic is not None:
                from .learned_train import ema_features
                for sg in segments:
                    ema = ema_features(standardize(Xe[sg], h['mean'], h['std']))
                    L_topic[sg] += (ema @ h['W_topic'] + h['ybar_topic']) / len(heads)
        _S.update(L_cur=L_cur, L_next=L_next, L_topic=L_topic)
    caps = [int(x) for x in args.capacities.split(',')]
    out = []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('fork')) as pool:
        for f in [pool.submit(_job, l, c) for c in caps for l in specs]:
            r = f.result(); out.append(r)
            print(f"S={r['capacity']} {r['policy']}: loads/pass {r['loads_per_pass']:.1f} {r['seconds']:.0f}s", flush=True)
    for r in out:
        d = next(x for x in out if x['policy'] == 'demand' and x['capacity'] == r['capacity'])
        r['model_ms_vs_demand'] = r['model_ms'] / d['model_ms']
        r['prefetches_per_pass'] = r['speculative_loads'] / r['passes']
        r.pop('cost_model', None)
    args.output.mkdir(parents=True)
    write_json(args.output / 'residency.json', out); write_csv(args.output / 'residency.csv', [{k: v for k, v in r.items() if k != 'segment_loads'} for r in out])
    write_json(args.output / 'config.json', dict({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               dataset_sha256=sha256(args.dataset), passes=n, quality=quality, stack_weights=stack_w,
               combiners={k: v.tolist() for k, v in combiners.items()}, next_head_sha256=sha256(args.next_head / 'next_head.npz')))
    print('Wrote', args.output)


if __name__ == '__main__':
    main()
