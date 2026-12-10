"""Request bootstrap and BF16 deployment checks for a completed, frozen study."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from dataset_utils import load_dataset
from prediction.run_alternatives import (ExistingBaseline, evaluate, restore,
                                         Meter, model_input, SEED, sha, write)


def paired_bootstrap(a_hits, b_hits, needed, repeats=4000):
    """Resample whole requests, preserving every pass and pair in each request."""
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, len(needed), size=(repeats, len(needed)))
    delta = ((a_hits[picks].sum(1)-b_hits[picks].sum(1))/needed[picks].sum(1))
    return dict(difference=float((a_hits.sum()-b_hits.sum())/needed.sum()),
                ci95=np.quantile(delta, [.025, .975]).tolist(),
                requests=len(needed), repeats=repeats, seed=SEED,
                method='paired whole-request percentile bootstrap of micro recall difference')


def matrix_macs(result):
    c = result['config']
    kind = c['kind']
    if kind.startswith('p1_r'):
        return (2048+6144)*int(kind.split('_r')[1]), 'candidate'
    if kind == 'linear':
        return 2048*6144, 'candidate'
    if kind in ('p2', 'shallow384'):
        return 2048*384+384*6144+(2*384*256 if kind == 'p2' else 0), 'candidate'
    if kind.startswith('p3'):
        return 2048*128+2*48*128*c['router_rank'], 'candidate (factored)'
    if kind.startswith('p4_'):
        groups, width = map(int, kind.split('_')[1:])
        return 2048*256+groups*256*width+width*6144, 'candidate'
    if kind == 'p6':
        return 31981568, 'two-position late pass; early pass costs 14811136'
    if kind == 'p9':
        return 159744, 'candidate, plus gathers/selection'
    if kind == 'union_rank':
        return (4096+6144)*96, 'two-position round'
    if kind == 'union_residual':
        return 4096*384+2*384*256+384*6144, 'two-position round'
    if kind == 'p10':
        return 2*2048*256+2*256*256+256*6144, 'two-position round'
    return (4096*6144 if result['name'] == 'existing_ridge' else 4096*256+256*6144), 'two-position round'


@torch.inference_mode()
def baseline_latency(path, raw):
    """Original raw-input normalization and readout, on the same GPU as new heads."""
    with np.load(path, allow_pickle=False) as source:
        saved = {k:source[k] for k in source.files if not k.endswith('json')}
    timings = {}
    for dtype in (torch.float32, torch.bfloat16):
        tensors = {k:torch.tensor(v, device=raw.device, dtype=dtype)
                   for k,v in saved.items() if k not in ('mean', 'scale', 'var')}
        mean = torch.tensor(saved['mean'], device=raw.device, dtype=torch.float32)
        scale = torch.tensor(saved['scale'], device=raw.device, dtype=torch.float32)
        def call():
            x = ((raw.flatten(1)-mean)/scale).to(dtype)
            if 'coef' in tensors:
                s = torch.nn.functional.linear(x, tensors['coef'], tensors['intercept'])
            else:
                z = torch.nn.functional.linear(x, tensors['w1'], tensors['b1']).relu()
                s = torch.nn.functional.linear(z, tensors['w2'], tensors['b2'])
            return s.unflatten(-1, (48, 128)).topk(8, dim=-1).indices
        for _ in range(20):
            call()
        torch.cuda.synchronize()
        gpu, host = [], []
        for _ in range(100):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t = time.perf_counter()
            a.record(); call(); b.record(); b.synchronize()
            gpu.append(a.elapsed_time(b)*1000)
            host.append((time.perf_counter()-t)*1e6)
        timings[str(dtype)] = dict(cuda_median_us=float(np.median(gpu)),
            cuda_p95_us=float(np.percentile(gpu, 95)), host_median_us=float(np.median(host)),
            repeats=100, positions=2)
    return timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='Completed study directory')
    args = parser.parse_args()
    output = args.output.resolve()
    if not (output/'complete.json').exists():
        raise SystemExit('Study must finish before this audit')
    if (output/'audit.json').exists():
        raise SystemExit('Audit already exists; refusing overwrite')
    torch.set_num_threads(4)
    results = json.loads((output/'validation_results.json').read_text())
    selected = json.loads((output/'selection.json').read_text())['selected']
    config = json.loads((output/'configuration.json').read_text())
    data = load_dataset(config['dataset'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    chosen = {r['name']:r for r in results if r['name'] in
              {selected['token']['name'], selected['union']['name'], 'existing_ridge', 'existing_mlp'}}
    checkpoint = torch.load(selected['token']['checkpoint'], weights_only=True)
    mean, scale = checkpoint['mean'].to(device), checkpoint['scale'].to(device)
    test_ids = np.flatnonzero(data['splits'] == 'test')
    test_prompts = data['prompt_ids'][test_ids]
    names = sorted(set(test_prompts))
    needed = np.array([data['Y'][test_ids[test_prompts == name]].sum(dtype=np.int64) for name in names])
    counts, reduced_precision = {}, {}
    test = (torch.tensor(data['X'][test_ids].astype(np.float32), device=device),
            torch.tensor(data['routing'][test_ids].astype(np.int64), device=device),
            torch.tensor(data['Y'][test_ids], device=device))
    test = ((test[0]-mean)/scale, *test[1:])
    expected_test = json.loads((output/'test_results.json').read_text())
    expected_by_name = {v['name']:v['metrics'] for v in expected_test.values()}
    for name, result in chosen.items():
        if sha(Path(result['checkpoint'])) != result['checkpoint_sha256']:
            raise ValueError('Frozen checkpoint changed')
        task, kind = result['config']['task'], result['config']['kind']
        model = (ExistingBaseline(Path(result['checkpoint']), mean, scale).to(device)
                 if kind == 'baseline' else restore(result, device))
        hits = []
        # Match the frozen evaluation's batch boundaries exactly, then aggregate
        # those same predictions by request for paired resampling.
        with torch.inference_mode():
            scores = torch.cat([model(model_input(test[0][i:i+128], kind)).float()
                                for i in range(0, len(test_ids), 128)])
        for request, denominator in zip(names, needed):
            ids = torch.tensor(np.flatnonzero(test_prompts == request), device=device)
            meter = Meter(device)
            meter.add(scores[ids], test[1][ids], test[2][ids].float(), task)
            metrics = meter.result(task)
            hits.append(round(metrics['union_recall8']*denominator))
        counts[name] = np.array(hits, dtype=np.int64)
        np.testing.assert_allclose(counts[name].sum()/needed.sum(),
                                   expected_by_name[name]['union_recall8'], atol=1e-12)
        if kind != 'baseline' and device == 'cuda':
            vi = np.flatnonzero(data['splits'] == 'validation')
            val = (torch.tensor(data['X'][vi].astype(np.float32), device=device),
                   torch.tensor(data['routing'][vi].astype(np.int64), device=device),
                   torch.tensor(data['Y'][vi], device=device))
            val = (((val[0]-mean)/scale).bfloat16(), *val[1:])
            bf16 = evaluate(model.bfloat16(), kind, task, val)
            reduced_precision[name] = dict(validation_bf16=bf16,
                union_recall8_delta=bf16['union_recall8']-result['validation']['union_recall8'],
                token_recall8_delta=(bf16['token_recall8']-result['validation']['token_recall8']
                                    if task == 'token' else None),
                note='BF16 model and normalized input; normalization itself computed in FP32')
    union = selected['union']['name']
    comparisons = {f'{union}_minus_{base}': paired_bootstrap(counts[union], counts[base], needed)
                   for base in ('existing_ridge', 'existing_mlp') if union != base}
    baseline_timings = {}
    if device == 'cuda':
        raw = torch.tensor(data['X'][test_ids[:1]].astype(np.float32), device=device)
        for name in ('existing_ridge', 'existing_mlp'):
            baseline_timings[name] = baseline_latency(chosen[name]['checkpoint'], raw)
    costs = {r['name']:dict(zip(('matrix_macs', 'unit'), matrix_macs(r))) for r in results}
    audit = dict(selection_sha256=sha(output/'selection.json'), source_sha256=sha(Path(__file__)),
                 paired_test_union=comparisons, reduced_precision=reduced_precision,
                 isolated_baseline_cuda=baseline_timings,
                 arithmetic=costs,
                 test_request_ids=names, needed=needed.tolist(),
                 request_hits={k:v.tolist() for k,v in counts.items()})
    write(output/'audit.json', audit)
    lines = ['', '## Request-level uncertainty and reduced precision', '']
    for name, comparison in comparisons.items():
        lo, hi = np.array(comparison['ci95'])*100
        lines.append(f"{name}: {comparison['difference']*100:+.2f} percentage points; "
                     f'paired request-bootstrap 95% interval [{lo:+.2f}, {hi:+.2f}].')
        lines.append('')
    for name, precision in reduced_precision.items():
        lines.append(f"{name}: BF16 validation union Recall@8 changed by "
                     f"{precision['union_recall8_delta']*100:+.3f} percentage points.")
        lines.append('')
    for name, timing in baseline_timings.items():
        lines.append(f"{name}: isolated BF16 two-state prediction, normalization and top-k: "
                     f"{timing['torch.bfloat16']['cuda_median_us']:.1f} µs CUDA median.")
        lines.append('')
    latencies = json.loads((output/'latencies.json').read_text())
    lines += ['## Arithmetic and isolated predictor latency', '',
              '| Model | Matrix MACs | Unit | BF16 CUDA median, µs |', '|---|---:|---|---:|']
    for r in results:
        kind, name = r['config']['kind'], r['name']
        if kind == 'baseline':
            timing = baseline_timings.get(name, {}).get('torch.bfloat16', {})
        else:
            positions = 1 if r['config']['task'] == 'token' else 2
            variant = 'folded' if kind.startswith('p3') else 'native'
            timing = latencies[name][f'{variant}_torch.bfloat16_positions{positions}']
        macs, unit = matrix_macs(r)
        median = f"{timing['cuda_median_us']:.1f}" if timing else '—'
        lines.append(f'| {name} | {macs:,} | {unit} | {median} |')
    lines += ['', 'Token latency is the first-candidate prediction; union latency requires both states. '
              'P6 arithmetic above is the late pass, while its table latency is the early pass. '
              'P3 arithmetic is factored, while its latency uses the equivalent folded path. '
              'Full precision, both positions, and both router implementations are in latencies.json. '
              'MACs exclude normalization, activation, ranking, and sparse lookup work.', '',
              'Quality uses deterministic expert-ID tie breaking. The isolated timing paths use fast top-k; '
              'they do not include the extra cost of enforcing that tie rule. BF16 increases ties, so '
              'deployment should preserve the measured quality policy or separately validate its selector.', '',
              '## Early availability versus late token accuracy', '',
              '| Model | Candidate 1 at step 1 | Candidate 1 at step 2 | Candidate 2 at step 2 |',
              '|---|---:|---:|---:|']
    for r in results:
        if r['config']['task'] != 'token':
            continue
        p1, p2 = r['validation']['position_recall8']
        early = r.get('early_position1_recall8', p1)
        lines.append(f"| {r['name']} | {100*early:.2f}% | {100*p1:.2f}% | {100*p2:.2f}% |")
    lines += ['', 'Only P6 exchanges information across candidate positions. Its early column is a separate '
              'h1-only evaluation; its later columns use both states. Other token heads process each state '
              'independently, so their candidate-one prediction is already available at step one. '
              'These are validation measurements; they do not measure copy readiness.', '',
              '## Optimization observations', '']
    by_name = {r['name']:r for r in results}
    for prefix in ('p1_r96', 'p2'):
        a, b = by_name[prefix+'_rankloss'], by_name[prefix+'_bce']
        delta = 100*(a['validation']['token_recall8']-b['validation']['token_recall8'])
        lines += [f'{prefix}: ranking loss versus BCE changes validation token Recall@8 by '
                  f'{delta:+.3f} percentage points under the fixed training configuration.', '']
    capped = [r['name'] for r in results if r.get('best_epoch') == config['epochs']]
    if capped:
        lines += ['These models select the final allowed epoch, so further optimization may change their ranking: '
                  + ', '.join(capped)+'.', '']
    lines += ['Intervals describe request sampling variability on this frozen dataset; '
              'they do not correct for architecture selection or establish transfer/throughput gains.', '',
              'Data follow-up: candidate token IDs can be recovered from the raw archives; '
              'P7 does not necessarily require a new GPU collection for that feature. '
              'A committed-route stream may be reconstructible from actual input IDs and position advances, '
              'but needs an independent audit including terminal requests. This run uses the validated merged '
              'dataset only and does not infer acceptance from previous-pass unions.', '']
    with (output/'report.md').open('a') as handle:
        handle.write('\n'.join(lines))
    plot(output, results)
    print(json.dumps(comparisons, indent=2))


def plot(output, results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
    tokens = sorted([r for r in results if r['config']['task'] == 'token'],
                    key=lambda r:r['validation']['token_recall8'])
    unions = sorted([r for r in results if r['config']['task'] == 'union'],
                    key=lambda r:r['validation']['union_recall8'])
    for ax, rows, metric, title in [(axes[0], tokens, 'token_recall8', 'Candidate token Recall@8'),
                                    (axes[1], unions, 'union_recall8', 'Full verify-pass union Recall@8')]:
        values = [100*r['validation'][metric] for r in rows]
        ax.barh([r['name'] for r in rows], values,
                color=['#667085' if r['name'].startswith('existing') else '#2563eb' for r in rows])
        ax.set_xlim(0, max(values)*1.15)
        for i, value in enumerate(values):
            ax.text(value+.3, i, f'{value:.2f}%', va='center', fontsize=8)
        ax.set_title(title)
        ax.set_xlabel('Validation recall (%)')
    fig.savefig(output/'comparison.png', dpi=180)
    fig.savefig(output/'comparison.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
