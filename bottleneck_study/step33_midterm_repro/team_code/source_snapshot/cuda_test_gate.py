"""Isolated-test native gate; compiling this helper never changes an environment."""
import ctypes
from pathlib import Path
import subprocess
import time


def build_gate(output):
    output = Path(output)
    subprocess.run(['cc', '-shared', '-fPIC', '-pthread', '-Wall', '-Wextra', '-Werror',
                    str(Path(__file__).with_suffix('.c')), '-o', str(output)],
                   check=True, timeout=30)
    return output


class HostGate:
    """CUDA invokes native gate_wait; the callback makes no CUDA/Python calls.

    Strong native state lifetime extends through stream synchronization. Timeout
    releases the stream independently of the Python thread. Failure to synchronize
    retains the state rather than freeing memory a callback could still access.
    """
    def __init__(self, library, timeout_ms=10000):
        self.lib = ctypes.CDLL(str(Path(library).resolve()))
        self.lib.gate_create.argtypes = [ctypes.c_long]
        self.lib.gate_create.restype = ctypes.c_void_p
        for name in ('gate_wait', 'gate_open', 'gate_destroy'):
            fn = getattr(self.lib, name)
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = None
        for name in ('gate_started', 'gate_expired'):
            fn = getattr(self.lib, name)
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = ctypes.c_int
        self.pointer = self.lib.gate_create(timeout_ms)
        if not self.pointer:
            raise MemoryError('Cannot allocate native test gate')
        self.timeout_ms = timeout_ms
        self.stream = None

    @property
    def expired(self):
        return bool(self.lib.gate_expired(self.pointer))

    def arm(self, stream):
        from cuda.bindings import driver
        self.stream = stream
        callback = ctypes.cast(self.lib.gate_wait, ctypes.c_void_p).value
        result, = driver.cuLaunchHostFunc(stream.cuda_stream, callback, self.pointer)
        if result != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f'cuLaunchHostFunc: {result}')
        deadline = time.monotonic() + self.timeout_ms / 1000
        while not self.lib.gate_started(self.pointer):
            if time.monotonic() >= deadline:
                raise TimeoutError('Native gate callback did not start')
            time.sleep(.001)
        return self

    def release(self):
        self.lib.gate_open(self.pointer)

    def close(self):
        if self.pointer is None:
            return
        self.release()
        if self.stream is not None:
            self.stream.synchronize()  # only AFTER releasing the gate
        self.lib.gate_destroy(self.pointer)
        self.pointer = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
