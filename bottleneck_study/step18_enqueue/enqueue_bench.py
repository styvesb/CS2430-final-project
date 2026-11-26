"""GPU microbenchmark (no model): is a 'non-blocking' pinned host-to-GPU expert copy really non-blocking for the host thread?

The residency backend submits every expert load from the model thread as two copy_(non_blocking=True) calls on a
dedicated transfer stream. step2 (link_bench) showed that 3000 back-to-back loads keep the host inside the copy
calls for 83% of the wall time. This script separates the possible causes:
  T1 idle       one expert on an idle stream: how long do the two calls take, how long the transfer
  T2 burst      k experts submitted back to back after idle: duration of every call by position in the burst
  T3 size       one copy of 0.5..64 MiB on an idle stream, and the same copy submitted behind a 64 MiB copy in flight
  T4 threads    a compute loop (matmul + a .cpu() sync per step, like one MoE layer) on the default stream, alone,
                with one expert submitted per step from the same thread, and with a helper thread submitting
                experts continuously: does submitting from another thread leave the compute loop undisturbed?
usage: enqueue_bench.py out.json
"""
import json, statistics as st, sys, threading, time, torch
dev = torch.device('cuda'); torch.manual_seed(2430)
N_SRC, SLOTS = 256, 64
src13 = torch.empty((N_SRC, 1536, 2048), dtype=torch.bfloat16).pin_memory()
src2 = torch.empty((N_SRC, 2048, 768), dtype=torch.bfloat16).pin_memory()
src13.view(torch.int16).random_(); src2.view(torch.int16).random_()
buf13 = torch.empty((SLOTS, 1536, 2048), dtype=torch.bfloat16, device=dev)
buf2 = torch.empty((SLOTS, 2048, 768), dtype=torch.bfloat16, device=dev)
stream = torch.cuda.Stream(device=dev)
EXPERT_BYTES = src13[0].numel() * 2 + src2[0].numel() * 2
now = time.perf_counter
med = lambda xs: sorted(xs)[len(xs) // 2]
out = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, expert_bytes=EXPERT_BYTES)

def warm():
    with torch.cuda.stream(stream), torch.no_grad():
        for i in range(SLOTS): buf13[i].copy_(src13[i], non_blocking=True); buf2[i].copy_(src2[i], non_blocking=True)
    stream.synchronize(); torch.cuda.synchronize()
warm()

# T1: single expert on an idle stream
a, b, total = [], [], []
with torch.no_grad():
    for i in range(300):
        s, d = (7 * i) % N_SRC, i % SLOTS; stream.synchronize()
        with torch.cuda.stream(stream):
            t0 = now(); buf13[d].copy_(src13[s], non_blocking=True); t1 = now(); buf2[d].copy_(src2[s], non_blocking=True); t2 = now()
        stream.synchronize(); t3 = now()
        a.append(t1 - t0); b.append(t2 - t1); total.append(t3 - t0)
out['T1_idle_single_expert'] = dict(first_call_us=med(a) * 1e6, second_call_us=med(b) * 1e6, transfer_ms=med(total) * 1e3,
                                    first_call_us_p90=sorted(a)[270] * 1e6, second_call_us_p90=sorted(b)[270] * 1e6)
print('T1', json.dumps(out['T1_idle_single_expert']), flush=True)

# T2: burst of k experts after idle; per-call durations by position
out['T2_burst'] = []
with torch.no_grad():
    for k in (1, 2, 4, 8, 16, 32, 64):
        calls = [[] for _ in range(2 * k)]; host, wall = [], []
        for rep in range(30):
            stream.synchronize()
            with torch.cuda.stream(stream):
                t0 = now()
                for j in range(k):
                    s, d = (rep * 13 + j) % N_SRC, j % SLOTS
                    ta = now(); buf13[d].copy_(src13[s], non_blocking=True); tb = now(); buf2[d].copy_(src2[s], non_blocking=True); tc = now()
                    calls[2 * j].append(tb - ta); calls[2 * j + 1].append(tc - tb)
                t1 = now()
            stream.synchronize(); t2 = now(); host.append(t1 - t0); wall.append(t2 - t0)
        row = dict(experts=k, host_ms=med(host) * 1e3, wall_ms=med(wall) * 1e3, host_fraction=med(host) / med(wall),
                   call_us_by_position=[round(med(c) * 1e6, 1) for c in calls[:16]], GB_per_s=k * EXPERT_BYTES / med(wall) / 1e9)
        out['T2_burst'].append(row); print('T2', json.dumps(row), flush=True)

# T3: copy size, idle vs behind a 64 MiB copy in flight
big_src = torch.empty(64 << 20, dtype=torch.uint8).pin_memory(); big_src.random_()
big_dst = torch.empty(64 << 20, dtype=torch.uint8, device=dev); big_dst2 = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
out['T3_size'] = []
with torch.no_grad():
    for mib in (0.5, 1, 2, 3, 4, 6, 8, 16, 32, 64):
        n = int(mib * (1 << 20)); idle, idle_total, behind = [], [], []
        for rep in range(40):
            stream.synchronize()
            with torch.cuda.stream(stream):
                t0 = now(); big_dst[:n].copy_(big_src[:n], non_blocking=True); t1 = now()
            stream.synchronize(); t2 = now(); idle.append(t1 - t0); idle_total.append(t2 - t0)
            with torch.cuda.stream(stream):
                big_dst2.copy_(big_src, non_blocking=True)
                t0 = now(); big_dst[:n].copy_(big_src[:n], non_blocking=True); t1 = now()
            behind.append(t1 - t0)
        stream.synchronize()
        row = dict(MiB=mib, idle_call_us=med(idle) * 1e6, idle_transfer_ms=med(idle_total) * 1e3, behind_64MiB_call_us=med(behind) * 1e6)
        out['T3_size'].append(row); print('T3', json.dumps(row), flush=True)

# T4: compute loop with and without concurrent expert submission
x = torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev); w = torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev)
STEPS = 1500

def compute(submit_inline=False):
    lat = []; sub = 0
    with torch.no_grad():
        for i in range(STEPS):
            t0 = now()
            if submit_inline:
                s, d = i % N_SRC, i % SLOTS
                with torch.cuda.stream(stream):
                    buf13[d].copy_(src13[s], non_blocking=True); buf2[d].copy_(src2[s], non_blocking=True)
                sub += 1
            y = x @ w
            for _ in range(8): y = y @ w * 1e-3
            y[0, :8].float().cpu()                 # the per-layer routing sync
            lat.append(now() - t0)
    return lat, sub

def helper(stop, counter):
    i = 0
    with torch.no_grad(), torch.cuda.stream(stream):
        while not stop.is_set():
            s, d = i % N_SRC, i % SLOTS
            buf13[d].copy_(src13[s], non_blocking=True); buf2[d].copy_(src2[s], non_blocking=True)
            i += 1
            if i % 16 == 0: stream.synchronize()   # bound the queue, as the real pool does by having finite slots
    counter.append(i)

def case(name, inline=False, threaded=False):
    torch.cuda.synchronize(); stream.synchronize(); stop = threading.Event(); counter = []; th = None
    if threaded: th = threading.Thread(target=helper, args=(stop, counter)); th.start(); time.sleep(0.05)
    t0 = now(); lat, sub = compute(inline); t1 = now()
    if th: stop.set(); th.join(); sub = counter[0]
    stream.synchronize(); torch.cuda.synchronize(); t2 = now()
    row = dict(case=name, step_ms_median=med(lat) * 1e3, step_ms_mean=st.mean(lat) * 1e3, loop_s=t1 - t0, experts_submitted=sub,
               transfer_GB_per_s=sub * EXPERT_BYTES / (t2 - t0) / 1e9)
    print('T4', json.dumps(row), flush=True); return row

compute(); out['T4_threads'] = [case('compute alone'), case('one expert submitted per step, same thread', inline=True),
                                case('helper thread submits continuously', threaded=True), case('compute alone (repeat)')]
json.dump(out, open(sys.argv[1], 'w'), indent=1)
