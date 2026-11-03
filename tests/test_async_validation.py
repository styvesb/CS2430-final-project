"""CPU regressions for independent GPU case execution and conservative metadata."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from residency import async_transfer_correctness as suite
from residency.transfer_lifecycle import Attribution, ManualEvent, State, TransferLifecycle


class AsyncValidationTests(unittest.TestCase):
    def test_case_failure_does_not_skip_other_processes(self):
        with tempfile.TemporaryDirectory() as root:
            output=Path(root)/'new'
            calls=[]
            def run(command,**kwargs):
                case=command[command.index('--case')+1]
                destination=Path(command[command.index('--output-dir')+1]);destination.mkdir()
                good=case!='A'
                (destination/'results.json').write_text(json.dumps(dict(passed=good)))
                calls.append(case)
                return SimpleNamespace(returncode=0 if good else 1)
            with patch.object(suite,'CASES',{'A':None,'B':None}),patch.object(
                    suite.subprocess,'run',side_effect=run),patch('sys.argv',[
                    'suite','--checkpoint','unused','--output-dir',str(output)]):
                with self.assertRaises(SystemExit):suite.main()
            self.assertEqual(calls,['A','B'])
            summary=json.loads((output/'summary.json').read_text())
            self.assertEqual(summary['failed_cases'],['A'])
            self.assertTrue(summary['cases']['B']['report']['passed'])

    def test_inconclusive_concurrency_is_not_a_failure(self):
        with tempfile.TemporaryDirectory() as root:
            output=Path(root)/'new'
            def run(command,**kwargs):
                destination=Path(command[command.index('--output-dir')+1]);destination.mkdir()
                (destination/'results.json').write_text(json.dumps(dict(passed=True,
                    result=dict(concurrency_status='inconclusive',initial_ready_pending=False))))
                return SimpleNamespace(returncode=0)
            with patch.object(suite,'CASES',{'async_diagnostic':None}),patch.object(
                    suite.subprocess,'run',side_effect=run),patch('sys.argv',[
                    'suite','--checkpoint','unused','--output-dir',str(output)]):
                suite.main()
            self.assertTrue(json.loads((output/'summary.json').read_text())['passed'])

    def test_deferred_reaping_never_publishes_ready(self):
        life=TransferLifecycle(1)
        h=life.reserve((0,0),'mandatory',Attribution('test',1,1))
        done=ManualEvent();life.submit(h,done)
        backend=SimpleNamespace(lifecycle=life)
        with suite.defer_reaping(backend):
            done.complete();life.poll()
            self.assertEqual(life.state(h),State.LOADING)
        life.poll();self.assertEqual(life.state(h),State.READY)
