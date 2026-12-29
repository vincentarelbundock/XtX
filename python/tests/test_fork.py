"""A forked process inherits the state of GCC's OpenMP runtime without its threads: the kernels must run on one
thread there, or they hang. Run in a fresh interpreter, so that no other thread of the test session is forked."""

import multiprocessing
import subprocess
import sys

import pytest

import XtX

SCRIPT = """
import multiprocessing as mp
import numpy as np
import pandas as pd
import XtX
from formulaic import model_matrix

XtX.options(threads=2)
XtX._core.min_chunk_rows(64)
rng = np.random.default_rng(1)
n = 6500
d = pd.DataFrame({"x": rng.normal(size=n), "f": rng.choice(list("abcdef"), n)})
D = model_matrix("x * f", d, materializer=XtX.FormulaicMaterializer)

def run():
    return [np.asarray(D), D.crossprod(), D.T @ np.ones(n), 
            XtX.design_products(D, V=np.eye(D.p), outputs="diag_xvxt")["diag_xvxt"]]

def child(q):
    q.put((XtX.options()["threads"], [np.asarray(v).copy() for v in run()]))

parent = run()
ctx = mp.get_context("fork")
q = ctx.Queue()
p = ctx.Process(target=child, args=(q,), daemon=True)
p.start()
try:
    threads, values = q.get(timeout=30)
finally:
    p.kill()
assert threads == 1
for a, b in zip(parent, values):
    np.testing.assert_allclose(b, a, rtol=1e-10, atol=1e-9)
assert XtX.options()["threads"] == 2
"""


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="no fork()")
@pytest.mark.skipif(XtX._core.max_threads() < 2, reason="one thread only")
def test_forked_process_uses_one_thread():
    out = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
