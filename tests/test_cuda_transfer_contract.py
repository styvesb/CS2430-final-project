"""CPU-only checks of the isolated backend API and stream dependency boundary."""
import os
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from residency.cache import TorchExpertStore
from residency.cuda_transfer import transfer_mode
from residency.transfer_lifecycle import (
    Attribution, LifecycleError, ManualEvent, State, StaleLoad, TransferLifecycle, WouldBlock,
)


class BackendContractTests(unittest.TestCase):
    def setUp(self):
        self.owner = Attribution('cpu', 1, 1)

    def test_default_and_invalid_mode(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(transfer_mode(), 'sync')
        with patch.dict(os.environ, {'VLLM_RESIDENCY_TRANSFER_MODE': 'async'}):
            self.assertEqual(transfer_mode(), 'async')
            self.assertEqual(transfer_mode('sync'), 'sync')
        with self.assertRaises(ValueError): transfer_mode('invalid')

    def test_sync_factory_and_fixed_contents(self):
        store = TorchExpertStore({(0,0):(torch.arange(4),torch.arange(2))},48,device='cpu')
        with patch.dict(os.environ, {'VLLM_RESIDENCY_TRANSFER_MODE':'sync'}):
            backend = store.open_transfer_backend()
        pointers = [b.data_ptr() for b in store.buffers]
        h = backend.load((0,0),'speculative',self.owner)
        self.assertEqual(backend.load((0,0),'mandatory',self.owner),h)
        self.assertEqual(backend.lifecycle.counts['submitted'],1)
        reader = backend.acquire(h)
        backend.release(h,reader)
        self.assertEqual(backend.poll()['readers'],0)
        for b,s in zip(store.buffers,store.weights[h.key]):
            self.assertTrue(torch.equal(b[h.slot],s))
        self.assertEqual(pointers,[b.data_ptr() for b in store.buffers])
        self.assertTrue(backend.drain()['closed'])
        with self.assertRaises(LifecycleError): store.open_transfer_backend()

    def test_async_rejects_cpu_and_missing_keys(self):
        store = TorchExpertStore({(0,0):(torch.ones(1),)},4,device='cpu')
        with self.assertRaises(ValueError): store.open_transfer_backend('async')
        backend = store.open_transfer_backend('sync')
        with self.assertRaises(KeyError): backend.load((1,0),'mandatory',self.owner)
        self.assertEqual(backend.lifecycle.snapshot()['occupied'],0)

    def test_loading_dependency_does_not_mark_ready(self):
        life = TransferLifecycle(1)
        h = life.reserve((0,0),'speculative',self.owner)
        e = ManualEvent();life.submit(h,e)
        waits = []
        reader = life.acquire(h,establish_dependency=waits.append)
        self.assertEqual(waits,[e])
        self.assertEqual(life.state(h),State.LOADING)
        self.assertEqual(life.counts['dependency_acquisitions'],1)
        with self.assertRaises(WouldBlock): life.evict(h)
        done = ManualEvent();life.release(h,reader,done)
        life.evict(h)
        done.complete();life.poll()
        self.assertEqual(life.snapshot()['occupied'],1)
        e.complete();life.poll()
        self.assertEqual(life.snapshot()['occupied'],0)

    def test_dependency_failures_and_bounds_do_not_acquire(self):
        life=TransferLifecycle(1)
        h=life.reserve((0,0),'mandatory',self.owner)
        with self.assertRaises(WouldBlock):life.acquire(h,establish_dependency=lambda e:None)
        life.submit(h,ManualEvent())
        def fail(e):raise ValueError('wait failed')
        with self.assertRaises(ValueError):life.acquire(h,establish_dependency=fail)
        self.assertEqual(life.snapshot()['readers'],0)
        life.acquire(h,establish_dependency=lambda e:None)
        with self.assertRaises(WouldBlock):life.acquire(h,establish_dependency=fail)

    def test_copied_and_foreign_handles_are_rejected(self):
        life=TransferLifecycle(1)
        h=life.reserve((0,0),'mandatory',self.owner)
        with self.assertRaises(StaleLoad):life.submit(replace(h),ManualEvent())
        other=TransferLifecycle(1)
        same=other.reserve((0,0),'mandatory',self.owner)
        self.assertEqual(same,h)
        with self.assertRaises(StaleLoad):life.evict(same)

    def test_poison_retains_ownership_and_rejects_work(self):
        store=TorchExpertStore({(0,0):(torch.ones(1),)},4,device='cpu')
        backend=store.open_transfer_backend('sync')
        def fail():raise RuntimeError('simulated CUDA failure')
        with self.assertRaises(LifecycleError):backend._cuda(fail)
        with self.assertRaises(LifecycleError):backend.load((0,0),'mandatory',self.owner)
        self.assertIs(backend.store,store)

    def test_exclusive_thread_ownership(self):
        store=TorchExpertStore({(0,0):(torch.ones(1),)},4,device='cpu')
        backend=store.open_transfer_backend('sync')
        with patch('residency.cuda_transfer.threading.get_ident',return_value=-1):
            with self.assertRaises(LifecycleError):backend.poll()


if __name__=='__main__':unittest.main()


class DebugTraceTests(unittest.TestCase):
    def test_trace_disabled_and_enabled(self):
        owner=Attribution('trace',1,1)
        store=TorchExpertStore({(0,0):(torch.ones(1),)},4,device='cpu')
        backend=store.open_transfer_backend('sync')
        self.assertIsNone(backend.debug_trace)
        events=[]
        backend.debug_trace=events.append
        h=backend.load((0,0),'mandatory',owner)
        self.assertEqual(backend.lifecycle.state(h),State.READY)
        operations=[e['operation'] for e in events if e['phase']=='end']
        self.assertIn('backend.load',operations)
        self.assertIn('lifecycle.reserve_poll',operations)
        for event in events:
            self.assertIn('timestamp_ns',event)
            if event['phase']=='end':self.assertGreaterEqual(event['duration_ns'],0)
