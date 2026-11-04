"""CPU-only next-use index; never owns cache slots, transfers or execution."""
from bisect import bisect_left
from collections import defaultdict
import os


def eviction_policy():
    value = os.getenv('VLLM_RESIDENCY_EVICTION_POLICY', 'default')
    if value not in ('default', 'belady'):
        raise ValueError('VLLM_RESIDENCY_EVICTION_POLICY must be default or belady')
    return value


class FutureAccessIndex:
    """Immutable per-key demand epochs, with no mutable replay cursor.

    An epoch represents an atomic execution group's simultaneous expert demand.
    Future information is only as complete as the supplied finite trace.
    """
    def __init__(self, accesses):
        positions = defaultdict(list)
        self.epochs = 0
        for epoch, keys in enumerate(accesses):
            for key in set(keys):
                positions[key].append(epoch)
            self.epochs = epoch + 1
        self.positions = {key: tuple(value) for key, value in positions.items()}

    @classmethod
    def from_records(cls, records):
        # Current validated trace excludes prefill/unsupported initial forwards.
        # Do not invent next uses across unknown intermediate/request boundaries.
        if not records or {r['request'] for r in records} != {0}:
            raise ValueError('Belady requires one complete supported request trace')
        previous = None
        for row in records:
            identity = row['source_identity']
            if previous is not None and (
                    any(identity[k] != previous[k] for k in ('worker', 'generation', 'request_id'))
                    or identity['sequence'] != previous['sequence'] + 1
                    or not 1 <= identity['target_start'] - previous['target_start'] <= 3):
                raise ValueError('Belady cannot cross missing/unsupported future trace steps')
            previous = identity
        return cls({(layer, int(e)) for position in routes for e in position}
                   for row in records for layer, routes in enumerate(row['routing']))

    def next_use(self, key, epoch):
        if not 0 <= epoch <= self.epochs:
            raise ValueError('Belady epoch outside trace')
        positions = self.positions.get(key, ())
        index = bisect_left(positions, epoch)
        return positions[index] if index < len(positions) else float('inf')

    def victim(self, candidates, epoch, recency):
        if not candidates:
            return None
        # Equal next uses preserve deterministic LRU then expert-ID tie breaking.
        return min(candidates, key=lambda key: (-self.next_use(key, epoch), recency[key], key))
