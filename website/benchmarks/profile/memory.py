"""Separate Linux heap profiling workers. Never preload into timing runs."""

import ctypes
import gc
import os
from pathlib import Path
import subprocess


def worker_env(work):
    source = Path(__file__).with_suffix(".c")
    adapter = work / "memory.so"
    allocator = os.environ.get("XTX_JEMALLOC", "libjemalloc.so.2")
    subprocess.run(["cc", "-shared", "-fPIC", "-o", adapter, source], check=True)
    return dict(LD_PRELOAD=allocator, XTX_HEAP=str(adapter.resolve()),
                XTX_HEAP_R=str(source.with_suffix(".R").resolve()))


def heap_meter():
    lib = ctypes.CDLL(os.environ["XTX_HEAP"])
    start, stop = lib.heap_begin, lib.heap_end
    start.restype = stop.restype = None
    values = (ctypes.c_double * 2)()

    def measure(call):
        gc.collect()
        start()
        result = call()
        stop(values)
        peak, allocated = map(int, values)
        if not 0 <= peak <= allocated:
            raise RuntimeError("Check jemalloc thread counters and XTX_JEMALLOC.")
        return result, peak, allocated

    return measure
