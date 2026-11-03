"""CPU-only lifecycle and timing invariants; no runtime/model loading."""
import unittest
from unittest.mock import Mock, patch
import numpy as np
import torch
from residency.cache import ExpertCache, TorchExpertStore
from residency.scheduler import ResidencyScheduler
from residency.load_tracking import LoadTracker


def fixture(capacity=1, predicted=1):
    store = TorchExpertStore({(0,e):(torch.tensor([float(e)]),) for e in range(4)},
                             capacity*4, device='cpu')
    cache = ExpertCache(store)
    return store, cache, ResidencyScheduler(cache, layers=1, experts=4,
                                           predicted_per_layer=predicted)


class LoadTrackingTests(unittest.TestCase):
    def test_repeated_hits_count_one_useful_load_and_pass_residency(self):
        _, cache, scheduler = fixture()
        scheduler.begin_pass(np.zeros((1,4))); scheduler.prepare_layer(0)
        record = cache.tracker.active[(0,0)]
        for _ in range(3):
            scheduler.ensure_experts(0,[0]); scheduler.release_experts()
        scheduler.finish_layer(0); scheduler.end_pass()
        d = cache.tracker.diagnostics()
        self.assertEqual(d['counts']['speculative_unique_used'],1)
        self.assertEqual(d['counts']['speculative_never_used_so_far'],0)
        self.assertEqual(record['demand_uses'],3)
        self.assertIsNotNone(record['first_demand_use'])
        self.assertEqual(d['recent_events'][-1]['residents'][0]['load_id'],record['load_id'])
        self.assertFalse(d['recent_events'][-1]['aborted'])
        self.assertEqual(scheduler.metrics['advance_calls'],3)
        self.assertEqual(scheduler.metrics['candidates_examined'],2)
        self.assertEqual(scheduler.metrics['skipped_resident'],1)

    def test_unused_eviction_preserves_origin_and_initiator(self):
        _, cache, scheduler = fixture()
        scheduler.begin_pass(np.zeros((1,4))); scheduler.prepare_layer(0)
        old = cache.tracker.active[(0,0)]['load_id']
        scheduler.ensure_experts(0,[1])
        e = cache.tracker.diagnostics()['recent_events'][0]
        self.assertEqual((e['load_id'],e['origin'],e['demand_uses']), (old,'speculative',0))
        self.assertEqual(e['status'],'evicted')
        self.assertEqual(e['evicted_by']['load_id'],cache.tracker.active[(0,1)]['load_id'])
        self.assertEqual(e['evicted_by']['origin'],'mandatory')
        self.assertEqual(cache.tracker.counts['speculative_evicted_never_used'],1)
        scheduler.abort_pass()
        self.assertTrue(cache.tracker.events[-1]['aborted'])

    def test_reload_after_speculative_eviction_is_observed_not_avoidable(self):
        _, cache, scheduler = fixture()
        cache.admit((0,1),kind='mandatory')
        scheduler.begin_pass(np.array([[1.,0.,0.,0.]])); scheduler.prepare_layer(0)
        scheduler.ensure_experts(0,[1])
        d = cache.tracker.diagnostics()
        self.assertEqual(d['counts']['observed_mandatory_reloads'],1)
        self.assertEqual(d['counts']['reloads_after_speculative_admission'],1)
        self.assertEqual(d['avoidable_reload_classification'],'not_established')
        reload = [e for e in d['recent_events'] if e['event']=='mandatory_reload'][0]
        self.assertEqual(reload['previous_eviction']['key'],(0,1))
        self.assertEqual(reload['previous_eviction']['evicted_by']['origin'],'speculative')

    def test_eviction_in_previous_pass_does_not_count_as_reload(self):
        _, cache, scheduler = fixture(predicted=0)
        scheduler.begin_pass(); scheduler.prepare_layer(0)
        scheduler.ensure_experts(0,[0]); scheduler.release_experts()
        scheduler.ensure_experts(0,[1]); scheduler.finish_layer(0); scheduler.end_pass()
        scheduler.begin_pass(); scheduler.prepare_layer(0); scheduler.ensure_experts(0,[0])
        self.assertEqual(cache.tracker.counts['observed_mandatory_reloads'],0)

    def test_warm_reset_preserves_ids_but_separates_carried_cohort(self):
        _, cache, _ = fixture()
        cache.admit((0,0),kind='speculative')
        tracker=cache.tracker; original=tracker.active[(0,0)]['load_id']
        tracker.reset_request(preserve_cache=True); tracker.begin_pass(); tracker.demand((0,0))
        self.assertEqual(tracker.active[(0,0)]['load_id'],original)
        self.assertEqual(tracker.counts['carried_speculative_first_used'],1)
        self.assertEqual(tracker.diagnostics()['counts']['speculative_unique_used'],0)
        self.assertEqual(tracker.diagnostics()['counts']['speculative_never_used_so_far'],0)
        tracker.end_pass(); tracker.reset_request()
        self.assertFalse(tracker.active)
        self.assertGreater(tracker.reserve_id(),original)

    def test_bounded_events_and_eviction_map(self):
        tracker=LoadTracker(event_limit=3); tracker.begin_pass()
        for i in range(20):
            tracker.loaded((0,0),tracker.reserve_id(),'speculative')
            tracker.evict((0,0),dict(load_id=i+100,key=(0,1),origin='mandatory'))
        self.assertEqual(len(tracker.events),3)
        self.assertEqual(len(tracker.last_eviction),1)
        self.assertEqual(tracker.counts['speculative_evicted_never_used'],20)
        self.assertEqual(tracker.diagnostics()['counts']['speculative_never_used_so_far'],20)
        self.assertEqual(tracker.diagnostics()['events_dropped'],17)
        tracker.end_pass(); self.assertFalse(tracker.last_eviction)

    def test_transfer_breakdowns_reuse_fences_and_partition_totals(self):
        store, cache, _ = fixture()
        store.synchronize=Mock()
        with patch('residency.cache.perf_counter_ns',side_effect=range(0,1000,10)):
            cache.admit((0,0),kind='speculative')
            cache.admit((0,1),(0,0),kind='mandatory')
        # Two load fences each, and exactly one pre-existing eviction fence.
        self.assertEqual(store.synchronize.call_count,5)
        for phase in ('pre_copy_wait','blocking_copy','post_copy_wait'):
            self.assertEqual(store.timing[phase+'_ns'],sum(
                store.timing[k+'_'+phase+'_ns'] for k in ('speculative','mandatory','unclassified')))
        self.assertEqual(store.timing['mandatory_eviction_wait_ns'],10)
        self.assertEqual(store.timing['speculative_eviction_wait_ns'],0)
        self.assertEqual(store.timing_kind,'unclassified')

    def test_failure_keeps_eviction_record_without_successful_load(self):
        store, cache, _ = fixture()
        cache.admit((0,0),kind='speculative')
        store.load=Mock(side_effect=RuntimeError('copy failed'))
        with self.assertRaisesRegex(RuntimeError,'copy failed'):
            cache.admit((0,1),(0,0),kind='mandatory')
        self.assertFalse(cache.tracker.active)
        self.assertEqual(cache.loads,1)
        self.assertEqual(cache.tracker.counts['mandatory_loads'],0)
        self.assertEqual(cache.tracker.events[-1]['load_id'],1)
        self.assertEqual(store.timing_kind,'unclassified')

    def test_scheduler_timers_partition_planning_and_count_skips(self):
        _, _, scheduler = fixture()
        with patch('residency.scheduler.perf_counter_ns',side_effect=range(0,100000,10)):
            scheduler.begin_pass(np.zeros((1,4))); scheduler.prepare_layer(0)
            scheduler.ensure_experts(0,[1]); scheduler.finish_layer(0); scheduler.end_pass()
        m=scheduler.metrics
        self.assertEqual(m['planning_admission_ns'],m['planning_control_ns']+
                         m['speculative_admission_ns']+m['planning_release_wait_ns'])
        self.assertGreater(m['prediction_ranking_ns'],0)
        self.assertGreater(m['victim_selection_ns'],0)
        self.assertGreater(m['victim_candidates_examined'],0)
        self.assertEqual(m['candidates_examined'],m['skipped_resident']+m['skipped_no_victim']+
                         m['skipped_lower_value']+m['speculative_loads'])

    def test_audit_checks_new_partitions(self):
        from copy import deepcopy
        from residency.measurement import audit_accounting
        store, cache, scheduler = fixture()
        scheduler.begin_pass(np.zeros((1,4))); scheduler.prepare_layer(0)
        scheduler.ensure_experts(0,[0]); scheduler.finish_layer(0); scheduler.end_pass()
        account=dict(scheduler=scheduler.metrics,cache_loads=cache.loads,cache_misses=cache.misses,
                     transfer_timing=store.timing,load_lifecycle=cache.tracker.diagnostics())
        self.assertTrue(audit_accounting(account,4))
        c=account['load_lifecycle']['counts']
        self.assertEqual(c['speculative_loads'],c.get('speculative_evicted_used',0)+
                         c.get('speculative_evicted_never_used',0)+c['speculative_resident_used']+
                         c['speculative_resident_never_used'])
        for field in ('timing','lifecycle'):
            bad=deepcopy(account)
            if field=='timing':bad['transfer_timing']['speculative_blocking_copy_ns']+=1
            else:bad['load_lifecycle']['counts']['speculative_unique_used']+=1
            with self.assertRaises(ValueError):audit_accounting(bad,4)
