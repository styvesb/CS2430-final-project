"""Mock-process tests for absolute deadlines and bounded restarts; CPU only."""
from datetime import datetime,timezone,timedelta
import importlib.util
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch,MagicMock

spec=importlib.util.spec_from_file_location('overnight_launcher',Path(__file__).resolve().parents[1]/'scripts/overnight_collection.py')
launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)

class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);now=datetime.now(timezone.utc)
        self.budget=dict(last_request_utc=(now+timedelta(hours=1)).isoformat(),stop_utc=(now+timedelta(hours=1,minutes=10)).isoformat(),max_process_starts=3)
        (self.root/'budget.json').write_text(json.dumps(self.budget));(self.root/'smoke_passed.json').write_text('{"validated_requests":5}')
        (self.root/'workload.jsonl').write_text('{}\n')
        self.patches=[patch.object(launcher,'CONTROL',self.root),patch.object(launcher,'RUN',self.root/'collection'),patch.object(launcher,'BUDGET',self.root/'budget.json'),patch.object(launcher,'WORKLOAD',self.root/'workload.jsonl'),patch.object(sys,'argv',['overnight_collection.py']),patch.object(launcher,'checkpoint',return_value={}),patch.object(launcher,'request_times',return_value=[])]
        for p in self.patches:p.start()
    def tearDown(self):
        for p in reversed(self.patches):p.stop()
        self.temp.cleanup()
    def test_timeout_terminates_owned_group_and_never_restarts(self):
        child=MagicMock(pid=123);child.wait.side_effect=[subprocess.TimeoutExpired('collector',1),0]
        with patch.object(launcher.subprocess,'Popen',return_value=child) as start,patch.object(launcher.os,'killpg') as kill:
            launcher.main()
        self.assertEqual(start.call_count,1);kill.assert_called_once_with(123,signal.SIGTERM)
        self.assertTrue((self.root/'deadline_stop.json').exists())
    def test_restarts_are_bounded_across_processes(self):
        child=MagicMock(pid=123);child.wait.return_value=1
        with patch.object(launcher.subprocess,'Popen',return_value=child) as start,patch.object(launcher.time,'sleep'):
            launcher.main()
            self.assertEqual(start.call_count,3)
            launcher.main()
            self.assertEqual(start.call_count,3)
    def test_expired_budget_refuses_launch(self):
        self.budget['last_request_utc']=(datetime.now(timezone.utc)-timedelta(seconds=1)).isoformat()
        (self.root/'budget.json').write_text(json.dumps(self.budget))
        with patch.object(launcher.subprocess,'Popen') as start:
            with self.assertRaises(SystemExit):launcher.main()
            start.assert_not_called()
