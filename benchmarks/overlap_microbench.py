"""Does a host-to-GPU expert copy really overlap with GPU compute, and how does a demand copy queue behind prefetches? (GPU, ~1 min, no model)

Uses expert-sized pinned tensors (gate_up 1536x2048 + down 2048x768, BF16 = 9.44 MB, as one Qwen3-30B-A3B expert) and the same pattern as
residency/cuda_transfer.py: non_blocking copies on a dedicated transfer stream, compute on the current stream, events for ordering.

Tests (all timed with CUDA events and wall clock, 7 repetitions, median reported):
  A  copy only             N copies back to back                         -> ms per expert, GB/s
  B  compute only          a compute-bound kernel chain (~38 ms) and a memory-bound chain (~38 ms, like expert GEMMs at batch 1-3)
  C  concurrent            the same compute plus N copies at the same time -> overlap efficiency = (A+B-C)/min(A,B); 1.0 = fully hidden
  D  head-of-line          K queued prefetch copies, then one 'demand' copy issued behind them on (i) the same stream,
                           (ii) a second stream, (iii) a second HIGH-priority stream -> ms until the demand copy completes
  E  compute slowdown      compute time alone vs with copies running (does the DMA traffic slow the kernels?)
  python benchmarks/overlap_microbench.py --out experiments/transfer_overlap_v1/microbench.json
"""
import argparse, json, statistics, time
from pathlib import Path
import torch

GATE_UP, DOWN = (1536, 2048), (2048, 768)


def timed(fn, reps=7):
    out = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t = time.perf_counter(); r = fn(); torch.cuda.synchronize()
        out.append((time.perf_counter() - t) * 1e3)
    return statistics.median(out), out


def main():
    p = argparse.ArgumentParser(); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--copies', type=int, default=16); a = p.parse_args()
    if a.out.exists(): raise SystemExit(f'Refusing to overwrite {a.out}')
    dev = torch.device('cuda')
    n_experts = 64
    src = [(torch.empty(GATE_UP, dtype=torch.bfloat16).pin_memory(), torch.empty(DOWN, dtype=torch.bfloat16).pin_memory()) for _ in range(n_experts)]
    for s0, s1 in src: s0.normal_(); s1.normal_()
    dst = [(torch.empty(GATE_UP, dtype=torch.bfloat16, device=dev), torch.empty(DOWN, dtype=torch.bfloat16, device=dev)) for _ in range(n_experts)]
    nbytes = sum(t.numel() * 2 for t in src[0])
    compute, transfer = torch.cuda.current_stream(), torch.cuda.Stream()
    transfer_hi = torch.cuda.Stream(priority=-1)

    def copies(stream, indices):
        with torch.cuda.stream(stream):
            for i in indices:
                for d, s in zip(dst[i], src[i]): d.copy_(s, non_blocking=True)
    N = a.copies

    # compute kernels, calibrated to ~38 ms (one decode pass of compute at 768 slots, per the earlier link timeline)
    x = torch.randn(4096, 4096, dtype=torch.bfloat16, device=dev)
    big = torch.empty(1 << 28, dtype=torch.bfloat16, device=dev)     # 512 MiB: a memory-bound chain
    def compute_bound(k):
        y = x
        for _ in range(k): y = (y @ x).clamp_(-1, 1)
        return y
    def memory_bound(k):
        for _ in range(k): big.add_(1.0)
    def calibrate(fn, target=38.0):
        fn(2); torch.cuda.synchronize(); t = time.perf_counter(); fn(10); torch.cuda.synchronize(); per = (time.perf_counter() - t) * 1e3 / 10
        return max(1, round(target / per))
    kc, km = calibrate(compute_bound), calibrate(memory_bound)
    res = dict(gpu=torch.cuda.get_device_name(), expert_bytes=nbytes, copies=N, compute_bound_iters=kc, memory_bound_iters=km)

    for _ in range(3): copies(transfer, range(N)); torch.cuda.synchronize()          # warm up
    A_ms, _ = timed(lambda: copies(transfer, range(N)))
    res['A_copy_only'] = dict(total_ms=A_ms, ms_per_expert=A_ms / N, GBps=N * nbytes / A_ms / 1e6)

    for name, fn, k in (('compute_bound', compute_bound, kc), ('memory_bound', memory_bound, km)):
        B_ms, _ = timed(lambda: fn(k))
        def both():
            copies(transfer, range(N)); fn(k)
        C_ms, _ = timed(both)
        # per-stream durations inside the concurrent run
        def both_events():
            e0, e1, e2, e3 = (torch.cuda.Event(enable_timing=True) for _ in range(4))
            e0.record(compute); transfer.wait_event(e0)
            with torch.cuda.stream(transfer): e2.record(transfer)
            copies(transfer, range(N))
            with torch.cuda.stream(transfer): e3.record(transfer)
            fn(k); e1.record(compute)
            torch.cuda.synchronize()
            return e0.elapsed_time(e1), e2.elapsed_time(e3)
        runs = [both_events() for _ in range(7)]
        res[f'C_concurrent_{name}'] = dict(compute_alone_ms=B_ms, copies_alone_ms=A_ms, together_ms=C_ms, sum_ms=A_ms + B_ms,
            overlap_efficiency=(A_ms + B_ms - C_ms) / min(A_ms, B_ms),
            compute_ms_when_overlapped=statistics.median(r[0] for r in runs), copy_ms_when_overlapped=statistics.median(r[1] for r in runs),
            compute_slowdown=statistics.median(r[0] for r in runs) / B_ms - 1)

    # D: queue K prefetches, then one demand copy; time until the demand copy completes, from the moment it was issued
    def head_of_line(stream_for_demand, K=N):
        torch.cuda.synchronize()
        copies(transfer, range(K))                                   # prefetch queue
        t = time.perf_counter()
        copies(stream_for_demand, [K])                               # the demand expert
        ev = torch.cuda.Event(); ev.record(stream_for_demand); ev.synchronize()
        return (time.perf_counter() - t) * 1e3
    for name, stream in (('same_stream', transfer), ('second_stream', torch.cuda.Stream()), ('second_stream_high_priority', transfer_hi)):
        runs = [head_of_line(stream) for _ in range(7)]
        res[f'D_demand_latency_{name}'] = dict(median_ms=statistics.median(runs), ideal_single_copy_ms=A_ms / N, queued_prefetches=N)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
