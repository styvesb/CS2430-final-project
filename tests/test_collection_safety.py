"""CPU-only fixed-budget controls; no GPU/model imports."""
from datetime import datetime,timezone,timedelta
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from collection_safety import BudgetGuard,StopCollection,validate_extension

class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.path=Path(self.temp.name)/'budget.json'
        now=datetime.now(timezone.utc)
        self.path.write_text(json.dumps(dict(last_request_utc=(now+timedelta(hours=1)).isoformat(),stop_utc=(now+timedelta(hours=1,minutes=10)).isoformat(),budget_end_utc=(now+timedelta(hours=2)).isoformat(),min_free_gib=10)))
        self.guard=BudgetGuard(self.path,self.path.parent)
    def tearDown(self):self.temp.cleanup()
    def test_deadline_blocks_new_request_before_shutdown(self):
        with patch('collection_safety.time.time',return_value=self.guard.last_request-30):
            with self.assertRaises(StopCollection):self.guard.check(minimum_seconds=90)
    def test_signal_stops_active_request(self):
        self.guard.signal_received=True
        with self.assertRaises(StopCollection):self.guard.check(in_request=True)
    def test_low_disk_stops_without_deletion(self):
        with patch('collection_safety.shutil.disk_usage',return_value=SimpleNamespace(free=1)):
            with self.assertRaises(StopCollection):self.guard.check()
        self.assertTrue(self.path.exists())
    def test_absolute_stop_cannot_be_extended_by_resume(self):
        with patch('collection_safety.time.time',return_value=self.guard.stop+1):
            with self.assertRaises(StopCollection):BudgetGuard(self.path,self.path.parent).check(in_request=True)
    def test_unsealed_extension_refused(self):
        from prompts.validate_workload import load_tokenizer
        with self.assertRaises(ValueError):validate_extension(self.path,None,None)
