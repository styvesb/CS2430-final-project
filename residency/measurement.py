"""CPU clocks and accounting checks; never synchronizes a device."""
from time import perf_counter_ns


def audit_accounting(account, slot_bytes):
    m=account['scheduler']
    if account['cache_loads'] != m['speculative_loads']+m['mandatory_loads']:
        raise ValueError('Unclassified or double-counted expert load')
    if account['cache_misses'] != m['mandatory_loads']:
        raise ValueError('Demand misses do not match successful mandatory loads')
    for kind in ('speculative','mandatory'):
        if m[kind+'_bytes'] != m[kind+'_loads']*slot_bytes:
            raise ValueError('Expert transfer byte accounting mismatch')
    timing=account.get('transfer_timing',{})
    if 'speculative_pre_copy_wait_ns' in timing:
        for phase in ('pre_copy_wait','blocking_copy','post_copy_wait'):
            if timing[phase+'_ns'] != sum(timing[k+'_'+phase+'_ns'] for k in
                                          ('speculative','mandatory','unclassified')):
                raise ValueError('Transfer timing partition mismatch')
    lifecycle=account.get('load_lifecycle')
    if lifecycle is not None:
        c=lifecycle['counts']
        if c.get('speculative_loads',0) != m['speculative_loads'] or c.get('mandatory_loads',0) != m['mandatory_loads']:
            raise ValueError('Load lifecycle/accounting mismatch')
        if c.get('speculative_loads',0) != c['speculative_unique_used']+c['speculative_never_used_so_far']:
            raise ValueError('Speculative usefulness partition mismatch')
    return True


class RequestClock:
    """Frontend wall-clock delivery times; speculative bursts remain bursts."""
    def __init__(self, clock=perf_counter_ns):
        self.clock=clock
        self.start=clock()
        self.events=[]
        self.tokens=0

    def observe(self, cumulative_tokens):
        if cumulative_tokens < self.tokens:
            raise ValueError('Requires cumulative output token counts')
        if cumulative_tokens > self.tokens:
            self.events.append((self.clock(),cumulative_tokens))
            self.tokens=cumulative_tokens

    def finish(self):
        end=self.clock()
        first=self.events[0][0] if self.events else None
        last=self.events[-1][0] if self.events else None
        decode=(last-first)/1e6 if first is not None else None
        return dict(request_latency_ms=(end-self.start)/1e6,
                    ttft_ms=(first-self.start)/1e6 if first is not None else None,
                    decode_delivery_ms=decode,
                    amortized_decode_ms_per_token_after_first=decode/(self.tokens-1) if self.tokens>1 else None,
                    completion_tail_ms=(end-last)/1e6 if last is not None else None,
                    output_tokens=self.tokens,
                    delivery_events=[dict(elapsed_ms=(t-self.start)/1e6,cumulative_tokens=n) for t,n in self.events])
