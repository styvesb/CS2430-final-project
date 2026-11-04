"""Offline supplemental CUDA activity samples, byte sizes and synchronization audit."""
import sys
import json
from pathlib import Path
from collections import Counter
from bisect import bisect_right
root=Path(sys.argv[1])
for mode in ('demand','guided'):
 events=json.loads((root/'async'/f'{mode}_profile_trace.json').read_text())['traceEvents']
 copies=[e for e in events if e.get('cat')=='gpu_memcpy' and e.get('args',{}).get('stream')==21]
 kernels=sorted([e for e in events if e.get('cat')=='kernel'],key=lambda e:e['ts'])
 ends=[];latest=0
 for k in kernels:
  latest=max(latest,k['ts']+k.get('dur',0));ends.append(latest)
 samples=[];overlap_names=Counter()
 for c in copies:
  index=bisect_right(ends,c['ts'])
  for k in kernels[index:]:
   if k['ts']>=c['ts']+c['dur']:break
   overlap=min(k['ts']+k['dur'],c['ts']+c['dur'])-max(k['ts'],c['ts'])
   if overlap>0:
    overlap_names[k['name']]+=overlap
    if len(samples)<12:samples.append(dict(copy_name=c['name'],copy_start_us=c['ts'],copy_duration_us=c['dur'],
      kernel_name=k['name'],kernel_start_us=k['ts'],kernel_duration_us=k['dur'],overlap_us=overlap,
      copy_stream=c['args']['stream'],kernel_stream=k['args'].get('stream')))
 syncs=[dict(name=e['name'],ts=e['ts'],duration_us=e.get('dur')) for e in events if
        e.get('name') in ('cudaDeviceSynchronize','cuCtxSynchronize')]
 last_gpu=max(e['ts']+e.get('dur',0) for e in events if e.get('cat') in ('kernel','gpu_memcpy'))
 summary=dict(device_sync_after_last_gpu_activity_us=[s['ts']-last_gpu for s in syncs],samples=samples,overlap_kernel_names_us=dict(overlap_names.most_common(10)),
     device_syncs=syncs,memcpy_counts_by_size=dict(Counter(str(e['args'].get('bytes')) for e in copies)))
 (root/f'{mode}_trace_details.json').write_text(json.dumps(summary,indent=2)+'\n')
 print(mode,'syncs',syncs,'overlap_kernels',list(overlap_names)[:5])
