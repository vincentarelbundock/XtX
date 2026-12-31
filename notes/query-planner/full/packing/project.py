"""Run once per instrumented extension with PYTHONPATH pointing at its python/src."""
import ctypes
import csv
import hashlib
import sys

import numpy as np
import XtX
from XtX import _core

peak = ctypes.c_size_t.in_dll(ctypes.CDLL(_core.__file__), "xtx_probe_peak")
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(["kind", "threads", "request", "bytes", "digest"])
rng = np.random.default_rng(512)
n, p = 30003, 32
x = np.asfortranarray(rng.standard_normal((n, p)))
names = [f"x{i}" for i in range(p)]
factor = dict(names=[f"f{i}" for i in range(32)], codes=np.arange(n) % 32, positions=list(range(32)))
for kind, terms in [
    ("columns", [dict(names=[a], values=[v]) for a, v in zip(names, x.T)]),
    ("matrix", [dict(names=names, values=list(x.T))]),
]:
    design = XtX.from_blocks([*terms, factor], n=n)
    X = np.asarray(design)
    ref = X.T @ X
    native = design._core_design()
    for threads in (1, 4):
        for request, coords in [
            ("numeric", [range(8), range(1, 9)]),
            ("factor", [[32, 43], [32, 53]]),
            ("mixed", [[31, 0, 38], [35, 2, 33]]),
            ("diagonal", [[31, 0, 38], [35, 2, 33]]),
        ]:
            a = np.array(coords, dtype=np.int32)
            peak.value = 0
            values, d = _core.gram_pairs(native, a, threads, True, True) if request == "diagonal" else (
                _core.gram_pairs(native, a, threads, True), None)
            mem = peak.value
            np.testing.assert_allclose(values, ref[tuple(a)], atol=1e-9)
            if request == "diagonal":
                np.testing.assert_allclose(d, ref.diagonal(), atol=1e-9)
                values = np.concatenate((values, d))
            out.writerow([kind, threads, request, mem, hashlib.sha256(values.tobytes()).hexdigest()])
