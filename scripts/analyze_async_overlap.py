"""Read actual CUDA activity trace; never infer overlap from CPU enqueue spans."""
import argparse
from collections import Counter,defaultdict
from bisect import bisect_right
import json
from pathlib import Path


def merged_intervals(others):
    merged=[]
    for start,end in sorted(others):
        if merged and start<=merged[-1][1]:merged[-1]=(merged[-1][0],max(end,merged[-1][1]))
        else:merged.append((start,end))
    return merged


def overlap_duration(interval,others):
    start,end=interval;parts=[]
    for a,b in others:
        a,b=max(a,start),min(b,end)
        if b>a:parts.append((a,b))
    total=0;last=start
    for a,b in sorted(parts):
        total+=max(0,b-max(a,last));last=max(last,b)
    return total


def analyze(path):
    events=json.loads(Path(path).read_text())['traceEvents']
    spans=[e for e in events if e.get('ph')=='X']
    annotations=[e for e in spans if e.get('name','').startswith('vpr.MoE.') or (e.get('name','').startswith('vpr.load') and e.get('name','').endswith('.copy'))]
    by_thread=defaultdict(list)
    for annotation in annotations:by_thread[annotation['tid']].append(annotation)
    for group in by_thread.values():group.sort(key=lambda e:e['ts'])
    starts={tid:[e['ts'] for e in group] for tid,group in by_thread.items()}
    launches={}
    moe=set();copy_origins={}
    for event in spans:
        if event.get('cat') not in ('cuda_runtime','cuda_driver'):continue
        corr=event.get('args',{}).get('correlation')
        launches[corr]=event
        group=by_thread.get(event.get('tid'),[])
        index=bisect_right(starts.get(event.get('tid'),[]),event['ts'])-1
        for annotation in group[index:index+1] if index>=0 else []:
            if (annotation.get('tid')==event.get('tid') and annotation['ts']<=event['ts']
                    and event['ts']<annotation['ts']+annotation.get('dur',0)):
                name=annotation['name']
                if name.startswith('vpr.MoE.'):moe.add(corr)
                if '.projection' in name and name.endswith('.copy'):
                    copy_origins[corr]='mandatory' if '.mandatory.' in name else 'speculative'
    copies=[e for e in spans if e.get('cat')=='gpu_memcpy'
            and e.get('args',{}).get('correlation') in copy_origins]
    kernels=[e for e in spans if e.get('cat')=='kernel']
    moe_kernels=[e for e in kernels if e.get('args',{}).get('correlation') in moe]
    intervals=[(e['ts'],e['ts']+e['dur']) for e in moe_kernels]
    all_intervals=[(e['ts'],e['ts']+e['dur']) for e in kernels]
    def fast_overlap(event,source):
        start,end=event['ts'],event['ts']+event['dur']
        intervals,ends=source
        index=bisect_right(ends,start)
        total=0
        for a,b in intervals[index:]:
            if a>=end:break
            total+=max(0,min(b,end)-max(a,start))
        return total
    merged=merged_intervals(intervals);moe_union=(merged,[b for a,b in merged])
    merged=merged_intervals(all_intervals);all_union=(merged,[b for a,b in merged])
    result=dict(expert_copy_events=len(copies),moe_kernel_events=len(moe_kernels),
        copy_streams=dict(Counter(str(e.get('args',{}).get('stream')) for e in copies)),
        moe_streams=dict(Counter(str(e.get('args',{}).get('stream')) for e in moe_kernels)),
        origins={},overlap_samples=[],activity_overlap_verified=False)
    for origin in ('mandatory','speculative'):
        selected=[e for e in copies if copy_origins[e['args']['correlation']]==origin]
        copy_us=sum(e['dur'] for e in selected)
        overlap_us=sum(fast_overlap(e,moe_union) for e in selected)
        delays=[max(0,e['ts']-launches[e['args']['correlation']]['ts']
                    -launches[e['args']['correlation']]['dur']) for e in selected]
        result['origins'][origin]=dict(copy_events=len(selected),actual_dma_duration_us=copy_us,
            dma_overlap_with_MoE_us=overlap_us,
            dma_overlap_with_any_kernel_us=sum(fast_overlap(e,all_union) for e in selected),launch_end_to_dma_start_us_sum=sum(delays))
    for copy in copies:
        if len(result['overlap_samples'])>=10:break
        for kernel in moe_kernels:
            duration=min(copy['ts']+copy['dur'],kernel['ts']+kernel['dur'])-max(copy['ts'],kernel['ts'])
            if duration>0:
                result['activity_overlap_verified']=True
                if len(result['overlap_samples'])<10:
                    result['overlap_samples'].append(dict(copy=copy['name'],kernel=kernel['name'],
                        copy_stream=copy['args'].get('stream'),kernel_stream=kernel['args'].get('stream'),
                        overlap_us=duration,copy_ts=copy['ts'],kernel_ts=kernel['ts']))
    result['trace_linking_complete']=bool(copies and moe_kernels)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('trace',type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(analyze(a.trace),indent=2)+'\n')
