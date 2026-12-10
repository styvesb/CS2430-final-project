"""Run the Part II offline study without loading the language model.

Run from repository root: .venv/bin/python -m prediction.run_alternatives --help
Outputs are exclusive, resumable by completed model, and never replace baselines.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import shutil
import time

import numpy as np
import torch
from torch import nn
from sklearn.cluster import MiniBatchKMeans

from dataset_utils import load_dataset
from prediction.alternatives import make_model, routing_labels, routing_loss, RouterProbe

SEED = 2430
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT/'experiments/vpr_merged_20261106_v1/eagle3_expert_demand_v3.npz'
BASELINES = ROOT/'experiments/vpr_prediction_scaling_20261106_v2/1463'


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(2**20), b''):
            result.update(block)
    return result.hexdigest()


def atomic_checkpoint(path, value):
    temporary = path.with_suffix('.next.pt')
    torch.save(value, temporary)
    os.replace(temporary, path)


class StudyData:
    def __init__(self, path, output, device):
        self.raw = load_dataset(path)
        self.device = device
        self.indices = {s: np.flatnonzero(self.raw['splits'] == s)
                        for s in ('train', 'validation', 'test')}
        # Only training rows enter the shared normalization fit.
        xt = self.raw['X'][self.indices['train']].reshape(-1, 2048).astype(np.float64)
        mean = xt.mean(0).astype(np.float32)
        scale = np.maximum(xt.std(0), 1e-6).astype(np.float32)
        del xt
        self.mean = torch.tensor(mean, device=device)
        self.scale = torch.tensor(scale, device=device)
        np.savez(output/'normalization.npz', mean=mean, scale=scale)
        self.arrays = {}
        for split in ('train', 'validation'):
            self.materialize(split)

    def materialize(self, split):
        if split in self.arrays:
            return self.arrays[split]
        ids = self.indices[split]
        x = torch.tensor(self.raw['X'][ids].astype(np.float32), device=self.device)
        x = (x - self.mean) / self.scale
        routing = torch.tensor(self.raw['routing'][ids].astype(np.int64), device=self.device)
        # Keep labels compressed; build float targets only for each batch.
        y = torch.tensor(self.raw['Y'][ids], device=self.device)
        self.arrays[split] = (x, routing, y)
        return self.arrays[split]


class Meter:
    def __init__(self, device):
        self.token_hits = torch.zeros(2, 48, dtype=torch.float64, device=device)
        self.n = 0
        self.union_hits = torch.zeros(2, 48, dtype=torch.float64, device=device)
        self.union_need = torch.zeros(48, dtype=torch.float64, device=device)
        self.occ_hits = torch.zeros(48, dtype=torch.float64, device=device)
        self.candidate_union_hits = torch.zeros(48, dtype=torch.float64, device=device)
        self.candidate_union_need = torch.zeros(48, dtype=torch.float64, device=device)

    def add(self, scores, routing, union, task):
        self.n += len(scores)
        token_y = routing_labels(routing[:, 1:])
        candidate_union = token_y.amax(1)
        if task == 'token':
            order = torch.argsort(scores, dim=-1, descending=True, stable=True)[..., :8]
            self.token_hits += token_y.gather(-1, order).sum((0, 3))
            # Comparator only: conditional independence is not assumed to be true.
            p = scores.sigmoid()
            scores = 1. - (1. - p).prod(1)
        order = torch.argsort(scores, dim=-1, descending=True, stable=True)[..., :16]
        for i, k in enumerate((8, 16)):
            self.union_hits[i] += union.gather(-1, order[..., :k]).sum((0, 2))
        counts = routing_labels(routing).sum(1)
        self.occ_hits += counts.gather(-1, order[..., :8]).sum((0, 2))
        self.union_need += union.sum((0, 2))
        self.candidate_union_hits += candidate_union.gather(-1, order[..., :8]).sum((0, 2))
        self.candidate_union_need += candidate_union.sum((0, 2))

    def result(self, task):
        th, uh, un, oh, ch, cn = [x.cpu().numpy() for x in (
            self.token_hits, self.union_hits, self.union_need, self.occ_hits,
            self.candidate_union_hits, self.candidate_union_need)]
        result = dict(passes=self.n, union_recall8=float(uh[0].sum()/un.sum()),
                      union_recall16=float(uh[1].sum()/un.sum()),
                      occurrence8=float(oh.sum()/(self.n*3*48*8)),
                      candidate_union_recall8=float(ch.sum()/cn.sum()),
                      union_layers8=(uh[0]/un).tolist())
        if task == 'token':
            result.update(token_recall8=float(th.sum()/(self.n*2*48*8)),
                          position_recall8=(th.sum(1)/(self.n*48*8)).tolist(),
                          token_layers8=(th.sum(0)/(self.n*2*8)).tolist(),
                          token_position_layer_hits=th.astype(np.int64).tolist())
        return result


def model_input(x, kind):
    return x.flatten(1) if kind.startswith('union_') else x


@torch.inference_mode()
def evaluate(model, kind, task, arrays, batch=128):
    x, routes, union = arrays
    model.eval()
    meter = Meter(x.device)
    for start in range(0, len(x), batch):
        xb = x[start:start+batch]
        scores = model(model_input(xb, kind)).float()
        if not torch.isfinite(scores).all():
            raise ValueError('Nonfinite predictions')
        meter.add(scores, routes[start:start+batch], union[start:start+batch].float(), task)
    return meter.result(task)


def selection_key(metrics, task):
    return ((metrics['token_recall8'], metrics['union_recall8']) if task == 'token'
            else (metrics['union_recall8'], metrics['occurrence8']))


def extract_routers(path, device, output):
    from safetensors import safe_open
    index = json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
    coefficients, info = [], []
    # safe_open maps individual tensors; expert/attention shards are not copied.
    for layer in range(48):
        key = f'model.layers.{layer}.mlp.gate.weight'
        with safe_open(path/index[key], framework='pt', device='cpu') as source:
            gate = source.get_tensor(key).float().to(device)
        _, singular, vh = torch.linalg.svd(gate, full_matrices=False)
        c = gate @ vh[:64].T
        # Global per-layer rescaling preserves subspace and conditioning.
        c = c / c.square().mean().sqrt().clamp_min(1e-8)
        coefficients.append(c.cpu())
        energy = singular.square().cumsum(0)/singular.square().sum()
        info.append(dict(layer=layer, shard=index[key], shape=list(gate.shape),
                         energy32=float(energy[31]), energy64=float(energy[63]),
                         gate_sha256=hashlib.sha256(gate.cpu().numpy().tobytes()).hexdigest()))
    coefficients = torch.stack(coefficients)
    torch.save(coefficients, output/'router_coefficients.pt')
    write(output/'routers.json', dict(source=str(path), layers=info,
        caveat='Singular energy is not a route-recall ceiling. Native gate inputs were not logged.'))
    return coefficients


def experiments():
    # Objective and architecture controls have the same rows and feature tap.
    configs = []
    for kind in ('p1_r96', 'p2'):
        for ranking in (False, True):
            configs.append(dict(kind=kind, ranking=ranking, task='token'))
    for kind in ('linear', 'shallow384', 'p1_r48', 'p1_r192',
                 'p4_1_64', 'p4_12_64', 'p4_48_16'):
        configs.append(dict(kind=kind, ranking=True, task='token'))
    for rank in (32, 64):
        configs.append(dict(kind='p3', router_rank=rank, ranking=True, task='token'))
    configs.append(dict(kind='p3_free', router_rank=32, ranking=True, task='token'))
    for kind in ('union_rank', 'union_residual', 'p10'):
        configs.append(dict(kind=kind, ranking=True, task='union'))
    configs.append(dict(kind='p6', ranking=True, task='token'))
    return configs


def experiment_name(config):
    return (config['kind'] + (f"_d{config['router_rank']}" if 'router_rank' in config else '')
            + ('_rankloss' if config['ranking'] else '_bce'))


def train(config, data, output, coefficients, args):
    name = experiment_name(config)
    directory = output/name
    directory.mkdir(exist_ok=True)
    if (directory/'result.json').exists():
        return json.loads((directory/'result.json').read_text())
    torch.manual_seed(SEED)
    kind, task = config['kind'], config['task']
    c = coefficients[..., :config.get('router_rank', 32)] if kind.startswith('p3') else None
    model = make_model(kind, c).to(data.device)
    lr = 1e-4 if kind == 'p6' else 3e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    x, routes, union = data.arrays['train']
    batch = 64 if kind == 'p6' else args.batch
    order_generator = torch.Generator(device=data.device).manual_seed(SEED)
    best, best_epoch, stale, history = None, 0, 0, []
    started = time.perf_counter()
    checkpoint = directory/'best.pt'
    for epoch in range(1, args.epochs+1):
        t = time.perf_counter()
        model.train()
        order = torch.randperm(len(x), device=data.device, generator=order_generator)
        total = torch.zeros((), device=data.device)
        for start in range(0, len(x), batch):
            ids = order[start:start+batch]
            xb = x[ids]
            target = union[ids].float() if task == 'union' else routing_labels(routes[ids, 1:])
            # Whole-batch early views train the same attention model without h2.
            if kind == 'p6' and torch.rand((), generator=order_generator, device=data.device) < .3:
                xb, target = xb[:, :1], target[:, :1]
            optimizer.zero_grad(set_to_none=True)
            scores = model(model_input(xb, kind))
            loss = routing_loss(scores, target, config['ranking'])
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite loss: {name}')
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(ids)
        metrics = evaluate(model, kind, task, data.arrays['validation'])
        row = dict(epoch=epoch, loss=float(total)/len(x), seconds=time.perf_counter()-t,
                   **{k: v for k, v in metrics.items() if not isinstance(v, list)})
        history.append(row)
        write(directory/'history.json', history)
        print(name, epoch, json.dumps(row), flush=True)
        if best is None or selection_key(metrics, task) > selection_key(best, task):
            best, best_epoch, stale = metrics, epoch, 0
            atomic_checkpoint(checkpoint, dict(config=config,
                state={k: v.detach().cpu() for k, v in model.state_dict().items()},
                mean=data.mean.cpu(), scale=data.scale.cpu(), epoch=epoch))
        else:
            stale += 1
        if stale >= args.patience:
            break
    saved = torch.load(checkpoint, weights_only=True)
    model.load_state_dict(saved['state'])
    persisted = evaluate(model, kind, task, data.arrays['validation'])
    if persisted != best:
        raise ValueError('Reloaded checkpoint does not reproduce metrics')
    parameters = sum(p.numel() for p in model.parameters())
    buffers = sum(p.numel() for p in model.buffers())
    result = dict(name=name, config=config, validation=persisted, best_epoch=best_epoch,
                  epochs=len(history), seconds=time.perf_counter()-started,
                  trainable_parameters=parameters, buffer_scalars=buffers,
                  bf16_mib=(parameters+buffers)*2/2**20,
                  checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
                  learning_rate=lr, batch_rounds=batch,
                  note='Token models share both positions; union models see both draft states. FP32 training.')
    if kind == 'p6':
        # First-position quality with h2 absent is a separate causal measurement.
        xv, rv, yv = data.arrays['validation']
        with torch.inference_mode():
            early_hits = torch.zeros(48, device=data.device)
            for i in range(0, len(xv), 128):
                scores = model(xv[i:i+128, :1])[:, 0]
                ids = torch.argsort(scores, descending=True, stable=True)[..., :8]
                early_hits += routing_labels(rv[i:i+128, 1]).gather(-1, ids).sum((0, 2))
        result['early_position1_recall8'] = float(early_hits.sum()/(len(xv)*48*8))
    if isinstance(model, RouterProbe):
        with torch.inference_mode():
            folded = model.folded()
            torch.testing.assert_close(model(x[:16]), folded(x[:16]), atol=2e-5, rtol=2e-4)
            result['folded_validation'] = evaluate(folded, kind, task, data.arrays['validation'])
    write(directory/'result.json', result)
    return result


class PrototypeProbe(nn.Module):
    def __init__(self, center, projection, prototypes, probabilities, temperature=.1):
        super().__init__()
        for name, value in [('center', center), ('projection', projection),
                            ('prototypes', prototypes), ('probabilities', probabilities)]:
            self.register_buffer(name, value)
        self.temperature = temperature

    def forward(self, x):
        z = nn.functional.normalize((x-self.center) @ self.projection, dim=-1)
        values, ids = (z @ self.prototypes.T).topk(4, dim=-1)
        weights = (values/self.temperature).softmax(-1)
        p = (weights[..., None] * self.probabilities[ids]).sum(-2)
        return p.clamp(1e-6, 1-1e-6).logit().unflatten(-1, (48, 128))


def prototype(data, output):
    directory = output/'p9_prototypes'
    directory.mkdir(exist_ok=True)
    if (directory/'result.json').exists():
        return json.loads((directory/'result.json').read_text())
    torch.manual_seed(SEED)
    start = time.perf_counter()
    x, routes, _ = data.arrays['train']
    flat = x.flatten(0, 1)
    sample = torch.randperm(len(flat), device=x.device)[:32768]
    center = flat.mean(0)
    _, _, projection = torch.pca_lowrank(flat[sample]-center, q=72, center=False, niter=3)
    projection = projection[:, :64]
    z = nn.functional.normalize((flat-center) @ projection, dim=-1)
    km = MiniBatchKMeans(64, random_state=SEED, batch_size=4096, n_init=3)
    clusters = km.fit_predict(z.cpu().numpy())
    centers = nn.functional.normalize(torch.tensor(km.cluster_centers_, device=x.device), dim=-1)
    # Assign to the normalized inference prototypes before fitting route counts.
    clusters = (z @ centers.T).argmax(-1)
    counts = torch.zeros(64, 6144, device=x.device)
    global_count = torch.zeros(6144, device=x.device)
    r = routes[:, 1:].flatten(0, 1)
    for i in range(0, len(flat), 512):
        y = routing_labels(r[i:i+512]).flatten(1)
        counts.index_add_(0, clusters[i:i+512], y)
        global_count += y.sum(0)
    population = torch.bincount(clusters, minlength=64).float()
    probabilities = (counts+32*(global_count/len(flat)))/(population[:, None]+32)
    best = None
    for temperature in (.03, .1, .3, 1.):
        model = PrototypeProbe(center, projection, centers, probabilities, temperature)
        metrics = evaluate(model, 'p9', 'token', data.arrays['validation'])
        if best is None or selection_key(metrics, 'token') > selection_key(best, 'token'):
            best, chosen = metrics, temperature
    model = PrototypeProbe(center, projection, centers, probabilities, chosen)
    checkpoint = directory/'best.pt'
    atomic_checkpoint(checkpoint, dict(config=dict(kind='p9', task='token', temperature=chosen),
        state={k:v.cpu() for k,v in model.state_dict().items()}, mean=data.mean.cpu(), scale=data.scale.cpu()))
    result = dict(name='p9_prototypes', config=dict(kind='p9', task='token', temperature=chosen),
                  validation=best, checkpoint=str(checkpoint), checkpoint_sha256=sha(checkpoint),
                  seconds=time.perf_counter()-start, trainable_parameters=0,
                  buffer_scalars=sum(b.numel() for b in model.buffers()),
                  bf16_mib=sum(b.numel() for b in model.buffers())*2/2**20,
                  min_cluster=int(population.min()), max_cluster=int(population.max()),
                  note='Train-only PCA/64 prototypes/smoothed route counts; validation selects temperature.')
    write(directory/'result.json', result)
    return result


def restore(result, device):
    saved = torch.load(result['checkpoint'], weights_only=True, map_location='cpu')
    config, state = saved['config'], saved['state']
    if config['kind'] == 'p9':
        model = PrototypeProbe(**state, temperature=config['temperature'])
    else:
        model = make_model(config['kind'], state.get('coefficients'))
    model.load_state_dict(state)
    return model.to(device).eval()


class ExistingBaseline(nn.Module):
    def __init__(self, path, mean, scale):
        super().__init__()
        with np.load(path, allow_pickle=False) as source:
            for key in source.files:
                if key.endswith('json'):
                    continue
                self.register_buffer(key, torch.tensor(source[key].astype(np.float32)))
        self.register_buffer('study_mean', mean)
        self.register_buffer('study_scale', scale)

    def forward(self, x):
        # Undo shared-position scaling, then apply the original 4096-D scaler.
        raw = x*self.study_scale + self.study_mean
        x = (raw.flatten(1)-self.mean)/self.scale
        if hasattr(self, 'coef'):
            out = nn.functional.linear(x, self.coef, self.intercept)
        else:
            out = nn.functional.linear(nn.functional.relu(nn.functional.linear(x, self.w1, self.b1)),
                                       self.w2, self.b2)
        return out.unflatten(-1, (48, 128))


def baseline_results(data):
    results = []
    for name in ('ridge', 'mlp'):
        path = BASELINES/f'{name}_best.npz'
        model = ExistingBaseline(path, data.mean, data.scale).to(data.device)
        metrics = evaluate(model, 'baseline', 'union', data.arrays['validation'])
        previous = json.loads((BASELINES/f'{name}_results.json').read_text())['validation']
        if abs(metrics['union_recall8']-previous['recall8']) > 1e-5:
            raise ValueError('Existing baseline reproduction failed')
        results.append(dict(name=f'existing_{name}', config=dict(kind='baseline', task='union'),
                            checkpoint=str(path), checkpoint_sha256=sha(path), validation=metrics))
    return results


@torch.inference_mode()
def benchmark(model, kind, task, data, repeats=100):
    """Isolated CUDA events + synchronized host timings. Not runtime TPOT."""
    results = {}
    if isinstance(model, RouterProbe):
        variants = [('factored', model), ('folded', model.folded())]
    else:
        variants = [('native', model)]
    raw = torch.tensor(data.raw['X'][data.indices['validation'][:1]].astype(np.float32), device=data.device)
    for variant, original in variants:
        for dtype in (torch.float32, torch.bfloat16):
            m = copy.deepcopy(original).to(dtype=dtype).eval()
            for positions in ((1, 2) if task == 'token' else (2,)):
                # p6 supports one-node-set inference; other token heads use 1 or 2 rows.
                xb = raw[:, :positions]
                def call():
                    z = ((xb-data.mean)/data.scale).to(dtype)
                    logits = m(model_input(z, kind))
                    return torch.topk(logits, 8, dim=-1).indices
                for _ in range(20):
                    call()
                torch.cuda.synchronize()
                gpu, host = [], []
                for _ in range(repeats):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    t = time.perf_counter()
                    start.record(); call(); end.record(); end.synchronize()
                    host.append((time.perf_counter()-t)*1e6)
                    gpu.append(start.elapsed_time(end)*1000)
                results[f'{variant}_{str(dtype)}_positions{positions}'] = dict(
                    cuda_median_us=float(np.median(gpu)), cuda_p95_us=float(np.percentile(gpu, 95)),
                    host_median_us=float(np.median(host)), repeats=repeats)
            del m
    return results


def finish(results, data, output):
    # Freeze both task winners BEFORE materializing any test features/labels.
    selected = {}
    for task in ('token', 'union'):
        eligible = [r for r in results if r['config']['task'] == task]
        selected[task] = max(eligible, key=lambda r: selection_key(r['validation'], task))
    freeze = output/'selection.json'
    if not freeze.exists():
        write(freeze, dict(selected={k:dict(name=r['name'], checkpoint=r['checkpoint'],
            sha256=r['checkpoint_sha256'], validation=r['validation']) for k,r in selected.items()},
            test_not_yet_evaluated=True, criterion='token R8 / full-pass union R8; occurrence tie break for union',
            created_unix=time.time()))
    else:
        prior = json.loads(freeze.read_text())['selected']
        if any(prior[k]['sha256'] != r['checkpoint_sha256'] for k,r in selected.items()):
            raise ValueError('Frozen selection changed')
    tests = {}
    if (output/'test_results.json').exists():
        tests = json.loads((output/'test_results.json').read_text())
    else:
        arrays = data.materialize('test')
        # Existing baselines also evaluated for a matched held-out comparison.
        for name, result in {**selected, **{r['name']:r for r in results if r['name'].startswith('existing_')}}.items():
            if sha(Path(result['checkpoint'])) != result['checkpoint_sha256']:
                raise ValueError('Checkpoint changed since validation')
            model = (ExistingBaseline(Path(result['checkpoint']), data.mean, data.scale).to(data.device)
                     if result['config']['kind'] == 'baseline' else restore(result, data.device))
            tests[name] = dict(name=result['name'], metrics=evaluate(model, result['config']['kind'],
                result['config']['task'], arrays), selection_sha256=sha(freeze))
        write(output/'test_results.json', tests)
    timing_path = output/'latencies.json'
    if not timing_path.exists():
        timing = {}
        for result in results:
            if result['config']['kind'] == 'baseline':
                continue
            model = restore(result, data.device)
            timing[result['name']] = benchmark(model, result['config']['kind'], result['config']['task'], data)
        write(timing_path, timing)
    rows = []
    for r in results:
        m = r['validation']
        rows.append(dict(name=r['name'], task=r['config']['task'],
            token_recall8=m.get('token_recall8'), union_recall8=m['union_recall8'],
            union_recall16=m['union_recall16'], occurrence8=m['occurrence8'],
            candidate_union_recall8=m['candidate_union_recall8'],
            parameters=r.get('trainable_parameters'), bf16_mib=r.get('bf16_mib'),
            best_epoch=r.get('best_epoch'), seconds=r.get('seconds')))
    with (output/'comparison.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    lines = ['# Part II offline predictor study', '',
        'All models use the frozen 1,463/75/75 request train/validation/test split. '
        'The two feature rows are the states used to sample the two candidates. '
        'Token labels are native routing rows 1 and 2; full-pass union includes seed row 0. '
        'Token heads use a product-of-complements comparator for full-pass scores, which omits an explicit seed prediction. '
        'The existing Ridge/MLP and direct union heads predict all three positions jointly.', '',
        '| Model | Task | Val token R8 | Val union R8 | Occurrence@8 | BF16 MiB |',
        '|---|---|---:|---:|---:|---:|']
    for r in rows:
        token = f"{100*r['token_recall8']:.2f}%" if r['token_recall8'] is not None else '—'
        memory = f"{r['bf16_mib']:.2f}" if r['bf16_mib'] is not None else '—'
        lines.append(f"| {r['name']} | {r['task']} | {token} | {100*r['union_recall8']:.2f}% | {100*r['occurrence8']:.2f}% | {memory} |")
    lines += ['', '## Frozen test comparison', '',
              '| Selection | Model | Token R8 | Union R8 | Occurrence@8 |', '|---|---|---:|---:|---:|']
    for key, value in tests.items():
        m = value['metrics']
        token = f"{100*m['token_recall8']:.2f}%" if 'token_recall8' in m else '—'
        lines.append(f"| {key} | {value['name']} | {token} | {100*m['union_recall8']:.2f}% | {100*m['occurrence8']:.2f}% |")
    lines += ['', '## Interpretation and limits', '',
        'This tests supervision, rank, nonlinear capacity, router structure, specialization, '
        'joint position attention, retrieval, and direct pass-union prediction. '
        'Use matched loss controls to attribute changes. The free P3 basis is a trainable-basis control. '
        'Router singular energy is recorded, but no native-input projection ceiling can be measured from these traces.', '',
        'P5 committed-route recurrence is deferred: the merged dataset has no acceptance/commit tags. '
        'Previous-pass demand includes rejected speculative inputs and must not be called committed history. '
        'P7 seed/token features and D2 distillation require additional aligned captures. '
        'P8 requires a separate contextual teacher and is deferred until these inexpensive baselines justify it. '
        'P11 requires measured deadline telemetry and is deferred. No target model was loaded and no instrumentation was modified.', '',
        'latencies.json measures isolated normalization, predictor, and top-k on CUDA in FP32/BF16. '
        'It does not measure expert transfer overlap, cache residency, accepted-token throughput, or live TPOT. '
        'BF16 memory is a scalar-count estimate; checkpoints and training are FP32. '
        'No end-to-end speedup or change in exact native verification is claimed.', '',
        'Unresolved dataset limitations remain: public semantic families lack a complete audit and multilingual '
        'templates may be related across held-out splits. Alignment follows the repository token/position policy; '
        'there is no shared execution identity in these legacy captures.']
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    write(output/'complete.json', dict(completed_unix=time.time(), models=len(results),
          selected={k:r['name'] for k,r in selected.items()}, report=str(output/'report.md')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--router-weights', type=Path, default=ROOT/'models/qwen3-target')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--patience', type=int, default=6)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--only', nargs='*', help='Optional exact experiment names, for smoke runs')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('CUDA required for this driver; CPU unit tests are separate')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    output = args.output.resolve()
    output.mkdir(exist_ok=args.resume, parents=True)
    configuration = dict(dataset=str(args.dataset.resolve()), dataset_sha256=sha(args.dataset),
        seed=SEED, epochs=args.epochs, patience=args.patience, batch=args.batch,
        torch=torch.__version__, gpu=torch.cuda.get_device_name(),
        configurations=experiments(), only=args.only, source_sha256={str(p.relative_to(ROOT)):sha(p)
        for p in (Path(__file__), ROOT/'prediction/alternatives.py')},
        training='AdamW, weight_decay=.01, FP32, lr=3e-4 (attention 1e-4)',
        split_policy='frozen workload metadata, no random row splits',
        union_policy='all three executed rows, including seed and rejected candidates')
    if (output/'configuration.json').exists():
        if json.loads((output/'configuration.json').read_text()) != configuration:
            raise ValueError('Resume configuration/source differs')
    else:
        write(output/'configuration.json', configuration)
        for source in (Path(__file__), ROOT/'prediction/alternatives.py'):
            shutil.copy2(source, output/source.name)
    subprocess.run(['git', 'status', '--short'], stdout=(output/'git_status.txt').open('w'), check=True)
    data = StudyData(args.dataset, output, 'cuda')
    print('Loaded splits', {s:len(i) for s,i in data.indices.items()}, flush=True)
    coefficients_path = output/'router_coefficients.pt'
    coefficients = (torch.load(coefficients_path, weights_only=True) if coefficients_path.exists()
                    else extract_routers(args.router_weights, 'cuda', output))
    results = baseline_results(data)
    write(output/'baseline_reproduction.json', results)
    for config in experiments():
        if args.only and experiment_name(config) not in args.only:
            continue
        result = train(config, data, output, coefficients, args)
        results.append(result)
        write(output/'validation_results.json', results)
    if not args.only:
        results.append(prototype(data, output))
        write(output/'validation_results.json', results)
        finish(results, data, output)
    print('Finished', output, flush=True)


if __name__ == '__main__':
    main()
