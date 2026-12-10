"""CUDA Graph timings with the same stable ranking policy as offline metrics."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from prediction.alternatives import RouterProbe
from prediction.run_alternatives import ExistingBaseline, restore, model_input, sha, write


@torch.inference_mode()
def measure(call, repeats=200):
    # Warm the allocator and library state on a non-default stream.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(10):
            call()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    expected = call().clone()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = call()
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for _ in range(20):
        graph.replay()
    torch.cuda.synchronize()
    device_times, host_times = [], []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t = time.perf_counter()
        start.record(); graph.replay(); end.record(); end.synchronize()
        device_times.append(start.elapsed_time(end)*1000)
        host_times.append((time.perf_counter()-t)*1e6)
    return dict(cuda_median_us=float(np.median(device_times)),
                cuda_p95_us=float(np.percentile(device_times, 95)),
                host_median_us=float(np.median(host_times)), repeats=repeats,
                replay_matches_eager=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='Completed study directory')
    args = parser.parse_args()
    torch.set_num_threads(4)
    output = args.output.resolve()
    destination = output/'graph_latencies.json'
    if destination.exists():
        raise SystemExit('Graph timings already exist; refusing overwrite')
    if not (output/'complete.json').exists():
        raise SystemExit('Study must finish first')
    results = json.loads((output/'validation_results.json').read_text())
    # Use a stored validation row, without reopening or evaluating test data.
    cache = Path('experiments/vpr_prediction_scaling_20261106_v2/data')
    validation = int(np.load(cache/'validation_indices.npy')[0])
    raw = torch.tensor(np.load(cache/'X.npy', mmap_mode='r')[validation:validation+1].astype(np.float32), device='cuda')
    saved = torch.load(next(r['checkpoint'] for r in results if r['name'] == 'p1_r96_bce'), weights_only=True)
    mean, scale = saved['mean'].cuda(), saved['scale'].cuda()
    timings = {}
    for result in results:
        name, kind, task = result['name'], result['config']['kind'], result['config']['task']
        if sha(Path(result['checkpoint'])) != result['checkpoint_sha256']:
            raise ValueError('Checkpoint changed')
        timings[name] = {}
        for dtype in (torch.float32, torch.bfloat16):
            if kind == 'baseline':
                # Fuse undo/reapply study normalization algebraically into the
                # original scaler so the baseline pays only its own preprocessing.
                model = ExistingBaseline(Path(result['checkpoint']), mean, scale).cuda().eval()
                original_mean, original_scale = model.mean.float(), model.scale.float()
                model.to(dtype)
                def forward(x):
                    z = ((x.flatten(1)-original_mean)/original_scale).to(dtype)
                    if hasattr(model, 'coef'):
                        return torch.nn.functional.linear(z, model.coef, model.intercept).unflatten(-1, (48,128))
                    z = torch.nn.functional.linear(z, model.w1, model.b1).relu()
                    return torch.nn.functional.linear(z, model.w2, model.b2).unflatten(-1, (48,128))
            else:
                model = restore(result, 'cuda')
                if isinstance(model, RouterProbe):
                    model = model.folded()
                model.to(dtype).eval()
                def forward(x):
                    return model(model_input(((x-mean)/scale).to(dtype), kind))
            for positions in ((1,2) if task == 'token' else (2,)):
                x = raw[:, :positions].clone()
                def call():
                    return torch.argsort(forward(x), dim=-1, descending=True, stable=True)[..., :8]
                key = f'{dtype}_positions{positions}'
                timings[name][key] = measure(call)
                print(name, key, timings[name][key], flush=True)
            del model
    write(destination, dict(source_sha256=sha(Path(__file__)), gpu=torch.cuda.get_device_name(),
        ranking='stable descending sort, ascending expert ID on ties',
        includes='raw input normalization, dtype conversion, readout, stable top-eight selection',
        excludes='copying input from host, graph setup, native target execution and transfer contention',
        timings=timings))
    lines = ['', '## CUDA Graph replay', '',
             'Each captured output exactly matches eager stable top-eight selection on the benchmark row. '
             'These timings include FP32 normalization and deterministic selection. P3 uses its folded readout. '
             'They isolate graph replay; live input staging, stream integration, target contention, '
             'and expert transfers remain unmeasured.', '',
             '| Model | BF16, first candidate µs | BF16, both candidates/union µs |', '|---|---:|---:|']
    for result in results:
        t = timings[result['name']]
        early = t.get('torch.bfloat16_positions1', {}).get('cuda_median_us')
        late = t['torch.bfloat16_positions2']['cuda_median_us']
        early_text = '—' if early is None else f'{early:.1f}'
        lines.append(f"| {result['name']} | {early_text} | {late:.1f} |")
    with (output/'report.md').open('a') as handle:
        handle.write('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
