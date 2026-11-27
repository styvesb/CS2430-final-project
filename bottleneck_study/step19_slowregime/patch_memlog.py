import sys
p = '/home/ubuntu/cs2430-bottleneck5/residency/vllm_storage.py'
s = open(p).read()
old = "    def diagnostics(self):\n        transfer = self.cache.transfer_backend\n"
new = '''    def _memlog(self):
        # Diagnostic side log (bottleneck prototype, off unless VPR_MEMLOG names a file): GPU allocator state at
        # every diagnostics call, to see whether slow requests coincide with allocator activity or a full device.
        import os
        path = os.getenv('VPR_MEMLOG')
        if not path:
            return
        try:
            import json, time, torch
            free, total = torch.cuda.mem_get_info(); s = torch.cuda.memory_stats()
            row = dict(t=time.time(), free=free, total=total,
                       allocated=s.get('allocated_bytes.all.current'), reserved=s.get('reserved_bytes.all.current'),
                       peak_allocated=s.get('allocated_bytes.all.peak'), peak_reserved=s.get('reserved_bytes.all.peak'),
                       alloc_retries=s.get('num_alloc_retries'), ooms=s.get('num_ooms'),
                       device_allocs=s.get('num_device_alloc'), device_frees=s.get('num_device_free'),
                       allocations=s.get('allocation.all.allocated'), segments=s.get('segment.all.current'),
                       inactive_split=s.get('inactive_split_bytes.all.current'))
            with open(path, 'a') as f:
                f.write(json.dumps(row) + '\\n')
        except Exception:
            pass

    def diagnostics(self):
        self._memlog()
        transfer = self.cache.transfer_backend
'''
assert s.count(old) == 1 and '_memlog' not in s
open(p, 'w').write(s.replace(old, new))
print('patched')
