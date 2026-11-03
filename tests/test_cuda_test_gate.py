"""CPU tests of the native gate's explicit release and independent timeout."""
from pathlib import Path
import tempfile
import threading
import time
import unittest

from residency.cuda_test_gate import HostGate, build_gate


class NativeGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.library = build_gate(Path(cls.temp.name)/'gate.so')

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_explicit_release(self):
        with HostGate(self.library, timeout_ms=2000) as gate:
            callback=threading.Thread(target=gate.lib.gate_wait,args=(gate.pointer,))
            callback.start()
            try:
                deadline=time.monotonic()+1
                while not gate.lib.gate_started(gate.pointer):
                    self.assertLess(time.monotonic(),deadline)
                    time.sleep(.001)
                self.assertFalse(gate.expired)
                self.assertTrue(callback.is_alive())
            finally:
                gate.release();callback.join(3)
            self.assertFalse(callback.is_alive())
            self.assertFalse(gate.expired)

    def test_native_timeout_without_release(self):
        with HostGate(self.library, timeout_ms=20) as gate:
            gate.lib.gate_wait(gate.pointer)
            self.assertTrue(gate.expired)

    def test_release_before_callback(self):
        with HostGate(self.library) as gate:
            gate.release()
            gate.lib.gate_wait(gate.pointer)
            self.assertFalse(gate.expired)
