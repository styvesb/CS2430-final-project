"""GPU microbenchmark (no model): raw pinned host-to-GPU copy rate for expert-sized tensors.

Uses the real Qwen3-30B-A3B expert shapes (gate/up 1536x2048 and down 2048x768, BF16 = 9 MiB)
with random data, a dedicated CUDA stream and non_blocking copies, as the residency backend does.
"""
import json, sys, time, torch
dev = torch.device('cuda'); torch.manual_seed(2430)
N_SRC, SLOTS, LOADS = 256, 64, 3000
src13 = torch.empty((N_SRC, 1536, 2048), dtype=torch.bfloat16).pin_memory()
src2 = torch.empty((N_SRC, 2048, 768), dtype=torch.bfloat16).pin_memory()
src13.view(torch.int16).random_(); src2.view(torch.int16).random_()
buf13 = torch.empty((SLOTS, 1536, 2048), dtype=torch.bfloat16, device=dev)
buf2 = torch.empty((SLOTS, 2048, 768), dtype=torch.bfloat16, device=dev)
stream = torch.cuda.Stream(device=dev)
bytes_each = src13[0].numel() * 2 + src2[0].numel() * 2

def run(name, body, total_bytes, repeats=3):
    rates, host = [], []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.cuda.stream(stream), torch.no_grad():
            body()
        t1 = time.perf_counter()          # host returned from enqueueing
        stream.synchronize()
        t2 = time.perf_counter()
        rates.append(total_bytes / (t2 - t0) / 1e9); host.append(t1 - t0)
    r = dict(case=name, GB_per_s=sorted(rates)[len(rates) // 2], GB_per_s_all=rates,
             host_enqueue_s=sorted(host)[len(host) // 2], wall_s=total_bytes / (sorted(rates)[len(rates) // 2] * 1e9))
    print(json.dumps(r)); return r

def per_expert():
    for i in range(LOADS):
        s, d = i % N_SRC, i % SLOTS
        buf13[d].copy_(src13[s], non_blocking=True); buf2[d].copy_(src2[s], non_blocking=True)

def batched64():
    for i in range(LOADS // SLOTS):
        s = (i * SLOTS) % (N_SRC - SLOTS + 1)
        buf13.copy_(src13[s:s + SLOTS], non_blocking=True); buf2.copy_(src2[s:s + SLOTS], non_blocking=True)

def blocking():
    for i in range(LOADS):
        s, d = i % N_SRC, i % SLOTS
        buf13[d].copy_(src13[s], non_blocking=False); buf2[d].copy_(src2[s], non_blocking=False)

out = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, expert_bytes=bytes_each, loads=LOADS, cases=[])
per_expert()  # warm-up
torch.cuda.synchronize()
out['cases'].append(run('per_expert_two_tensors_async', per_expert, LOADS * bytes_each))
out['cases'].append(run('batched_64_experts_per_copy', batched64, (LOADS // SLOTS) * SLOTS * bytes_each))
out['cases'].append(run('per_expert_blocking_copy', blocking, LOADS * bytes_each))
c = out['cases'][0]
out['ms_per_expert'] = bytes_each / (c['GB_per_s'] * 1e9) * 1e3
out['host_enqueue_us_per_expert_bare_copy'] = c['host_enqueue_s'] / LOADS * 1e6
json.dump(out, open(sys.argv[1], 'w'), indent=2)
print('ms per expert %.4f | bare host enqueue %.1f us per expert' % (out['ms_per_expert'], out['host_enqueue_us_per_expert_bare_copy']))
