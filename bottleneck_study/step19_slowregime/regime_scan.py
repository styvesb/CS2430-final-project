"""Flag requests that ran in the host-stall regime (kernel memory compaction active).
usage: regime_scan.py [RESULTS_ROOT]     (default: the folder above this one)
For every run with a requests.jsonl: per request, non-transfer time per pass = (latency - 0.7045 ms x loads) / passes.
A request is flagged when that is 40 ms above the run's lower-quartile value ('S' measured request, 's' reference or
warm-up request, '.' normal). Prints one line per run and the list of flagged measured requests."""
import glob, json, os, sys
root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
total = flagged = 0
for f in sorted(glob.glob(os.path.join(root, 'step*', '*', 'requests.jsonl'))):
    rows = []
    for line in open(f):
        r = json.loads(line); ex = (r.get('diagnostics') or {}).get('measurement', {}).get('execution', {})
        if not ex.get('cache_loads'): continue
        passes = ex['load_lifecycle']['counts']['completed_passes']; lat = r['timing']['request_latency_ms']
        rows.append((r['kind'], r['mode'], r['max_tokens'], r['prompt_id'], lat, (lat - 0.7045 * ex['cache_loads']) / passes, passes))
    if len(rows) < 8: continue
    base = sorted(x[5] for x in rows)[len(rows) // 4]
    seq = ''.join(('S' if x[0] == 'measured' else 's') if x[5] > base + 40 else '.' for x in rows)
    total += sum(x[0] == 'measured' for x in rows); flagged += seq.count('S')
    print(f"{os.path.relpath(os.path.dirname(f), root):44s} n={len(rows):3d} normal {base:6.1f} ms/pass  flagged measured {seq.count('S'):3d} other {seq.count('s'):3d}  {seq}")
    for x in rows:
        if x[0] == 'measured' and x[5] > base + 40:
            print(f"      {x[1]:10s} {x[2]:3d} tok {x[3]}  latency {x[4]:7.0f} ms  {x[5]:6.1f} ms/pass  excess {(x[5] - base) * x[6]:6.0f} ms")
print(f"measured requests: {total}, flagged: {flagged}")
