"""Opt-in bounded async observations; never influences admission or eviction."""
from collections import Counter,deque
from time import perf_counter_ns


class AsyncMetrics:
    def __init__(self,backend):
        self.backend=backend
        self.records={}
        self.counts=Counter()
        self.gpu_ns=Counter()
        self.current=None
        self.wait_pairs=[]
        self.pass_samples=deque(maxlen=128)

    def event(self,stream):
        import torch
        event=torch.cuda.Event(enable_timing=True)
        event.record(stream)
        return event

    def start(self, *, duplicate=False):
        self.collect()
        self.counts['requests']+=1
        if duplicate:
            self.counts['duplicate_requests']+=1
            return None
        return dict(cpu_ns=perf_counter_ns(),prerequisite=self.event(self.backend.transfer_stream),
                    spec_ahead=sum(r['handle'].origin=='speculative' and not r['completed']
                                   for r in self.records.values()))

    def submitted(self,handle,record):
        if len(self.records)>=2*self.backend.store.capacity:
            raise RuntimeError('Async metric record bound violated')
        record.update(handle=handle,completed=False,used=False,evicted=False)
        self.records[handle.load_id]=record
        self.current=record
        self.counts[handle.origin+'_submitted']+=1
        if handle.origin=='mandatory' and record['spec_ahead']:
            self.counts['mandatory_behind_speculative']+=1
            self.counts['speculative_bytes_ahead_sum']+=record['spec_ahead']*self.backend.store.slot_bytes
        pending=sum(not r['completed'] for r in self.records.values())
        self.counts['peak_pending']=max(self.counts['peak_pending'],pending)
        self.counts['peak_pending_bytes']=self.counts['peak_pending']*self.backend.store.slot_bytes
        self.counts['peak_queue_depth']=self.counts['peak_pending']

    def mark(self,name):
        if self.current is not None:self.current[name]=self.event(self.backend.transfer_stream)

    def end(self,completion):
        self.current['completion']=completion
        self.counts['enqueue_cpu_ns']+=perf_counter_ns()-self.current['cpu_ns']
        self.current=None

    def demand(self,handle,ready):
        record=self.records.get(handle.load_id)
        self.counts['ready_hits' if ready else 'in_flight_hits']+=1
        if record is not None:
            if not record['used'] and handle.origin=='speculative':
                self.counts['speculative_first_demand_ready' if ready else 'speculative_first_demand_pending']+=1
            record['used']=True

    def evict(self,handle):
        self.counts['logical_evictions']+=1
        record=self.records.get(handle.load_id)
        if record is not None:record['evicted']=True

    def host(self,event):
        if event['phase']=='end':
            name=event['operation']
            if name.endswith('synchronize') or name=='mandatory.predecessor_backpressure':
                self.counts[name+'_host_ns']+=event['duration_ns']
            if name=='compute.wait_ready':self.counts['compute_ready_dependencies']+=1
            if name=='transfer.wait_previous_reader_or_write':self.counts['slot_reuse_dependencies']+=1

    def before_wait(self):
        self.collect()
        if len(self.wait_pairs)>=2*self.backend.store.capacity:
            self.counts['dropped_wait_timing_samples']+=1
            return None
        return self.event(self.backend.compute_stream)

    def after_wait(self,start):
        if start is not None:self.wait_pairs.append((start,self.event(self.backend.compute_stream)))

    def collect(self):
        remaining=[]
        for start,end in self.wait_pairs:
            if end.query():self.gpu_ns['compute_ready_wait_bracket']+=int(start.elapsed_time(end)*1e6)
            else:remaining.append((start,end))
        self.wait_pairs=remaining
        for load_id,record in list(self.records.items()):
            completion=record.get('completion')
            if not record['completed'] and completion is not None and completion.query():
                record['completed']=True
                self.counts[record['handle'].origin+'_completed']+=1
                self.counts['submission_to_observed_completion_ns']+=perf_counter_ns()-record['cpu_ns']
                for first,last,label in (('prerequisite','copy_begin','prerequisite_bracket'),
                                         ('copy_begin','copy_end','copy_bracket')):
                    self.gpu_ns[label]+=int(record[first].elapsed_time(record[last])*1e6)
                for name in ('prerequisite','copy_begin','copy_end'):record.pop(name,None)
            if record['evicted'] and record['completed']:
                if record['handle'].origin=='speculative' and not record['used']:
                    self.counts['speculative_evicted_never_used']+=1
                del self.records[load_id]

    def pass_boundary(self,pass_id,phase):
        self.collect()
        if len(self.pass_samples)==self.pass_samples.maxlen:self.counts['pass_samples_dropped']+=1
        self.pass_samples.append(dict(pass_id=pass_id,phase=phase,
            pending=sum(not r['completed'] for r in self.records.values())))

    def snapshot(self):
        self.collect()
        return dict(counts=dict(self.counts),gpu_bracket_ns=dict(self.gpu_ns),pass_samples=list(self.pass_samples),
            outstanding=sum(not r['completed'] for r in self.records.values()),
            retained_records=len(self.records),
            speculative_resident_never_used=sum(r['handle'].origin=='speculative' and not r['used']
                and not r['evicted'] for r in self.records.values()))
