"""CPU-only time budget from a saved torch.profiler/CUPTI chrome trace (C4E captures).

Reports how wall time divides between host-to-device expert copies, GPU kernels and idle,
using interval unions of actual GPU activity records. Read-only on the source trace.
"""
import json, sys, statistics as st

def union(iv):
    iv = sorted(iv); total = 0.0; cs = ce = None; merged = []
    for s, e in iv:
        if cs is None: cs, ce = s, e
        elif s <= ce: ce = max(ce, e)
        else: merged.append((cs, ce)); cs, ce = s, e
    if cs is not None: merged.append((cs, ce))
    return merged

def length(m): return sum(e - s for s, e in m)

def intersect(a, b):
    i = j = 0; out = 0.0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0]); e = min(a[i][1], b[j][1])
        if e > s: out += e - s
        if a[i][1] < b[j][1]: i += 1
        else: j += 1
    return out

def analyse(path):
    ev = json.load(open(path))['traceEvents']
    span = next(e for e in ev if e.get('cat') == 'Trace')
    copies = [e for e in ev if e.get('cat') == 'gpu_memcpy' and e['name'].startswith('Memcpy HtoD (Pinned')
              and e['args'].get('bytes', 0) >= 1 << 20]
    kernels = [e for e in ev if e.get('cat') == 'kernel']
    moe = [e for e in kernels if e['name'] == 'fused_moe_kernel']
    loads = [e for e in ev if e.get('cat') == 'user_annotation' and e['name'] == 'vpr.backend.load']
    gpu_moe = [e for e in ev if e.get('cat') == 'gpu_user_annotation' and e['name'].startswith('vpr.MoE.layer')]
    iv = lambda es: union([(e['ts'], e['ts'] + e['dur']) for e in es])
    c, k, m, l = iv(copies), iv(kernels), iv(moe), iv(loads)
    gpu_first = min(e['ts'] for e in copies + kernels); gpu_last = max(e['ts'] + e['dur'] for e in copies + kernels)
    window = gpu_last - gpu_first
    both = length(union(c + k))
    nbytes = sum(e['args']['bytes'] for e in copies)
    rates = [e['args']['bytes'] / e['dur'] * 1e6 / 1e9 for e in copies if e['dur'] > 0]
    ordered = sorted(copies, key=lambda e: e['ts'])
    gaps = [b['ts'] - (a['ts'] + a['dur']) for a, b in zip(ordered, ordered[1:])]
    small = [g for g in gaps if g < 50]
    out = dict(
        trace=path, profiler_span_s=span['dur'] / 1e6, gpu_window_s=window / 1e6,
        expert_copy_events=len(copies), expert_copy_bytes_GB=nbytes / 1e9,
        copy_busy_s=length(c) / 1e6, copy_busy_share_of_window=length(c) / window,
        copy_rate_GBps_while_copying=nbytes / length(c) * 1e6 / 1e9,
        per_event_rate_GBps_median=st.median(rates), per_event_rate_GBps_p10=sorted(rates)[len(rates) // 10],
        per_expert_copy_ms=length(c) / (len(copies) / 2) / 1e3,
        kernel_busy_s=length(k) / 1e6, kernel_busy_share=length(k) / window,
        fused_moe_kernel_s=length(m) / 1e6, kernels=len(kernels),
        copy_and_kernel_overlap_s=intersect(c, k) / 1e6,
        gpu_idle_s=(window - both) / 1e6, gpu_idle_share=(window - both) / window,
        host_backend_load_s=length(l) / 1e6, host_backend_load_calls=len(loads),
        host_backend_load_us_each=length(l) / max(1, len(loads)),
        gaps_between_copies=dict(n=len(gaps), sum_s=sum(gaps) / 1e6, under_50us_n=len(small),
                                 under_50us_sum_s=sum(small) / 1e6, median_us=st.median(gaps),
                                 over_1ms_n=sum(g > 1000 for g in gaps), over_1ms_sum_s=sum(g for g in gaps if g > 1000) / 1e6),
        gpu_moe_annotation_s=length(iv(gpu_moe)) / 1e6)
    return out

if __name__ == '__main__':
    results = [analyse(p) for p in sys.argv[2:]]
    json.dump(results, open(sys.argv[1], 'w'), indent=2)
    for r in results:
        print(json.dumps(r, indent=1))
