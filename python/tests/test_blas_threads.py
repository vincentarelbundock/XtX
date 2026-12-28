"""The threads of SciPy's BLAS while XtX runs its own: one per block of rows, and the setting restored after."""

import threading
import time

import numpy as np
import pandas as pd
import pytest

import XtX
from XtX import _core

N = 40_000

pytestmark = [
    pytest.mark.skipif(_core.blas_threads() is None, reason="XtX does not control the threads of this BLAS"),
    pytest.mark.skipif(_core.max_threads() < 2, reason="one thread"),
]


@pytest.fixture
def design():
    rng = np.random.default_rng(7)
    data = pd.DataFrame(rng.normal(size=(N, 20)), columns=[f"v{i}" for i in range(20)])
    old, blas = XtX.options(threads=2), _core.blas_threads(2)
    if _core.blas_threads() < 2:
        XtX.options(**old)
        pytest.skip("the BLAS has one thread")
    yield XtX.design_matrix("+".join(data.columns), data)
    XtX.options(**old)
    _core.blas_threads(blas)


def operations(D):
    rng = np.random.default_rng(3)
    B, Y, w = rng.normal(size=(D.p, 5)), rng.normal(size=(N, 5)), rng.uniform(size=N)
    A = rng.normal(size=(D.p, D.p))
    V = A.T @ A
    return {
        "quadratic_diagonal": lambda: XtX.quadratic_diagonal(D, V),
        "crossprod": D.crossprod,
        "weighted": lambda: D.crossprod(weights=w),
        "transpose": lambda: D.T @ Y,
        "product": lambda: D @ B,
        "qr": lambda: XtX.qr(D),
    }


@pytest.mark.parametrize("name", ["quadratic_diagonal", "crossprod", "weighted", "transpose", "product", "qr"])
def test_one_blas_thread_in_regions(design, name):
    run = operations(design)[name]
    done = threading.Event()

    def work():
        while not done.is_set():
            run()

    worker = threading.Thread(target=work)
    worker.start()
    try:
        # (the kernels release the GIL: this thread reads the setting while they run)
        end = time.monotonic() + 20
        while _core.blas_threads() != 1 and time.monotonic() < end:
            pass
        seen = time.monotonic() < end
    finally:
        done.set()
        worker.join()
    assert seen
    assert _core.blas_threads() == 2


def test_concurrent_calls_restore_the_setting(design):
    ops = list(operations(design).values())
    errors = []

    def work(k):
        try:
            for i in range(12):
                ops[(i + k) % len(ops)]()
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    workers = [threading.Thread(target=work, args=(k,)) for k in range(4)]
    for t in workers:
        t.start()
    for t in workers:
        t.join()
    assert not errors
    assert _core.blas_threads() == 2


def test_one_thread_is_several_bit_for_bit(design):
    run = operations(design)["quadratic_diagonal"]
    several = run()
    XtX.options(threads=1)
    np.testing.assert_array_equal(run(), several)
    assert _core.blas_threads() == 2
