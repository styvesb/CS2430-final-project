"""Bounded diagnostic state; never participates in cache policy."""
from collections import Counter, deque
from copy import deepcopy


class LoadTracker:
    RESIDENT_SNAPSHOT_LIMIT = 256

    def __init__(self, event_limit=128):
        self.next_id = 0
        self.pass_id = 0
        self.next_use = 0
        self.active = {}
        self.last_eviction = {}
        self.events = deque(maxlen=event_limit)
        self.counts = Counter()
        self.pass_active = False
        self.speculative_seen = set()

    def reset_request(self, preserve_cache=False):
        self.counts.clear()
        self.events.clear()
        self.last_eviction.clear()
        self.speculative_seen.clear()
        self.pass_active = False
        if not preserve_cache:
            self.active.clear()
        for record in self.active.values():
            record['carried'] = True
        self.counts['carried_loads'] = len(self.active)

    def begin_pass(self):
        self.pass_id += 1
        self.pass_active = True
        self.last_eviction.clear()
        self.speculative_seen.clear()

    def reserve_id(self):
        self.next_id += 1
        return self.next_id

    def evict(self, key, initiator):
        record = self.active.pop(key)
        event = dict(record, event='eviction', pass_id=self.pass_id,
                     status='evicted', evicted_by=initiator)
        self.last_eviction[key] = event
        self.events.append(event)
        self.counts['evictions'] += 1
        if record['origin'] == 'speculative' and not record['carried']:
            suffix = 'used' if record['demand_uses'] else 'never_used'
            self.counts['speculative_evicted_'+suffix] += 1

    def loaded(self, key, load_id, origin):
        if origin == 'speculative' and self.pass_active:
            if key in self.speculative_seen:
                self.counts['repeated_speculative_admissions'] += 1
            self.speculative_seen.add(key)
        previous = self.last_eviction.get(key) if self.pass_active else None
        if origin == 'mandatory' and previous is not None:
            self.counts['observed_mandatory_reloads'] += 1
            self.counts['reloads_after_'+previous['evicted_by']['origin']+'_admission'] += 1
            self.events.append(dict(event='mandatory_reload', load_id=load_id,
                                    key=key, pass_id=self.pass_id,
                                    previous_eviction=deepcopy(previous)))
        self.active[key] = dict(load_id=load_id, key=key, origin=origin,
                                loaded_pass=self.pass_id, demand_uses=0,
                                first_demand_pass=None, first_demand_use=None,
                                status='resident', carried=False)
        self.counts[origin+'_loads'] += 1

    def demand(self, key):
        record = self.active[key]
        self.next_use += 1
        if record['demand_uses'] == 0:
            record['first_demand_pass'] = self.pass_id
            record['first_demand_use'] = self.next_use
            if record['origin'] == 'speculative':
                self.counts['carried_speculative_first_used' if record['carried']
                            else 'speculative_unique_used'] += 1
        record['demand_uses'] += 1
        self.counts['demand_uses'] += 1

    def end_pass(self, aborted=False):
        if self.pass_active:
            self.counts['aborted_passes' if aborted else 'completed_passes'] += 1
            # Diagnostic snapshot only. Copying every resident on every pass
            # grows with cache size, so large caches record the count instead.
            detailed = len(self.active) <= self.RESIDENT_SNAPSHOT_LIMIT
            self.events.append(dict(event='pass_completion', pass_id=self.pass_id,
                                    aborted=aborted, resident_count=len(self.active),
                                    residents=deepcopy(list(self.active.values())) if detailed else []))
        self.pass_active = False
        self.last_eviction.clear()
        self.speculative_seen.clear()

    def diagnostics(self):
        counts = dict(self.counts)
        counts['repeated_speculative_admissions'] = self.counts['repeated_speculative_admissions']
        counts['speculative_unique_used'] = self.counts['speculative_unique_used']
        counts['speculative_never_used_so_far'] = (self.counts['speculative_loads']
                                                  - self.counts['speculative_unique_used'])
        for used in (True, False):
            counts['speculative_resident_'+('used' if used else 'never_used')] = sum(
                r['origin'] == 'speculative' and not r['carried']
                and bool(r['demand_uses']) == used for r in self.active.values())
        return dict(counts=counts, residents=deepcopy(list(self.active.values())),
                    recent_events=deepcopy(list(self.events)), event_limit=self.events.maxlen,
                    events_dropped=max(0, self.counts['evictions']
                        + self.counts['observed_mandatory_reloads']
                        + self.counts['completed_passes'] + self.counts['aborted_passes']
                        - len(self.events)),
                    avoidable_reload_classification='not_established')
