"""CPU-only producer publication and offline recovery regression tests."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from residency import execution_trace as xt
from residency.execution_trace_runner import preserve_failure
from residency.trace_report import finalize, merge


class FinalizationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.old = xt._sink
        self.sink = xt.configure(self.directory, 'test')
        xt.select('test')
        xt.emit('request.submitted', __name__)

    def tearDown(self):
        xt._sink = self.old
        self.temp.cleanup()

    def test_repeated_flush(self):
        path = xt.flush()
        before = Path(path).read_bytes()
        self.assertEqual(xt.flush(), path)
        xt.emit('late', __name__)
        self.assertEqual(Path(path).read_bytes(), before)
        self.assertEqual(len(self.sink.records), 2)

    def test_distinct_and_forked_producers(self):
        first = self.sink.flush()
        xt._after_fork()
        second = xt._sink.flush()
        self.assertNotEqual(first, second)
        self.assertEqual(xt._sink.records, [])

    def test_collision(self):
        path = self.directory / f'producer-{self.sink.producer}.jsonl'
        path.write_text('another owner')
        with self.assertRaises(FileExistsError): self.sink.flush()
        self.assertEqual(path.read_text(), 'another owner')

    def test_partial_retry(self):
        with patch.object(os, 'fsync', side_effect=OSError('disk failure')):
            with self.assertRaises(OSError): self.sink.flush()
        partial = Path(self.sink.partial_path)
        self.assertTrue(partial.exists())
        self.assertFalse(list(self.directory.glob('*.jsonl')))
        path = self.sink.flush()
        self.assertEqual(Path(path).read_bytes(), partial.read_bytes())
        self.assertEqual(len(Path(path).read_text().splitlines()), 1)

    def test_cleanup_does_not_retry_finalization(self):
        self.sink.finalizing = True
        with patch.object(xt, 'flush', side_effect=AssertionError):
            preserve_failure(xt, ValueError('original'))

    def test_cleanup_failure_preserves_original(self):
        original = ValueError('original')
        with patch.object(xt, 'flush', side_effect=OSError('disk')) as flush:
            preserve_failure(xt, original)
        self.assertEqual(flush.call_count, 1)
        self.assertIn('disk', original.__notes__[0])

    def test_offline_incomplete_recovery_and_order(self):
        path = Path(self.sink.flush())
        original = path.read_bytes()
        events, issues = finalize(self.directory, output_directory=self.directory/'recovered')
        self.assertEqual(path.read_bytes(), original)
        self.assertTrue(any('request.completed' in i['message'] for i in issues))
        self.assertTrue((self.directory/'recovered/execution_report.md').exists())
        self.assertEqual(merge(list(reversed(events))), events)
        with self.assertRaises(ValueError): merge(events+events)

    def test_real_fork_reinitializes_collector(self):
        parent = self.sink.producer
        pid = os.fork()
        if pid == 0:
            try:
                xt.select('test')
                xt.emit('child', __name__)
                xt.flush()
                os._exit(0)
            except BaseException:
                os._exit(1)
        _, status = os.waitpid(pid, 0)
        self.assertEqual(status, 0)
        child = next(self.directory.glob('producer-*.jsonl'))
        self.assertNotIn(parent, child.name)
        self.assertEqual(json.loads(child.read_text().splitlines()[0])['pid'], pid)
        self.sink.flush()
        self.assertEqual(len(list(self.directory.glob('producer-*.jsonl'))), 2)
