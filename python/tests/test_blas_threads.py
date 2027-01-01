"""The threads of SciPy's BLAS while XtX runs its own: one per block of rows, and the setting restored after."""

import platform
import threading
import time

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix
from _roundoff import assert_within_roundoff
import scipy
from formulaic import model_matrix

import XtX
from XtX import quadratic_diagonal
from XtX import _core

N = 40_000

several_threads = pytest.mark.skipif(_core.max_threads() < 2, reason="one thread")
openblas = pytest.mark.skipif(_core.blas_threads() is None, reason="XtX does not control the threads of this BLAS")
accelerate = pytest.mark.skipif(_core.accelerate_state() is None, reason="not Accelerate, or before macOS 15")


NAMES = ["quadratic_diagonal", "crossprod", "weighted", "transpose", "product", "qr"]


def numeric_design(build=design_matrix):
    rng = np.random.default_rng(7)
    data = pd.DataFrame(rng.normal(size=(N, 20)), columns=[f"v{i}" for i in range(20)])
    # (with interactions: D.T @ Y and D @ B do not use the BLAS for plain columns)
    return build("+".join([*data.columns, *(f"v0:{v}" for v in data.columns[1:])]), data)


@pytest.fixture
def design():
    old, blas = XtX.options(threads=2), _core.blas_threads(2)
    if _core.blas_threads() < 2:
        XtX.options(**old)
        pytest.skip("the BLAS has one thread")
    yield numeric_design()
    XtX.options(**old)
    _core.blas_threads(blas)


def operations(D):
    rng = np.random.default_rng(3)
    B, Y, w = rng.normal(size=(D.p, 5)), rng.normal(size=(N, 5)), rng.uniform(size=N)
    A = rng.normal(size=(D.p, D.p))
    V = A.T @ A
    return {
        "quadratic_diagonal": lambda: quadratic_diagonal(D, V),
        "crossprod": D.crossprod,
        "weighted": lambda: D.crossprod(weights=w),
        "transpose": lambda: D.T @ Y,
        "product": lambda: D @ B,
        "qr": lambda: XtX.qr(D),
    }


@several_threads
@openblas
@pytest.mark.parametrize("name", NAMES)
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


@several_threads
@openblas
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


def check_quadratic_threads(D):
    A = np.random.default_rng(3).normal(size=(D.p, D.p))
    V = A.T @ A
    X = numeric_design(model_matrix).to_numpy(dtype=float)
    expected = ((X @ V) * X).sum(axis=1)
    # The dense reference uses two successive length-p reductions.
    scale = ((abs(X) @ abs(V)) * abs(X)).sum(axis=1)
    for threads in (2, 1):
        XtX.options(threads=threads)
        got = quadratic_diagonal(D, V)
        np.testing.assert_array_equal(quadratic_diagonal(D, V), got)
        assert_within_roundoff(got, expected, scale, 2 * D.p)


@several_threads
@openblas
def test_quadratic_with_one_and_several_threads(design):
    check_quadratic_threads(design)
    assert _core.blas_threads() == 2


def test_accelerate_is_found():
    blas = scipy.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]
    if "accelerate" not in blas.lower() or int(platform.mac_ver()[0].split(".")[0]) < 15:
        pytest.skip("not Accelerate, or before macOS 15")
    assert _core.accelerate_state() is not None


@several_threads
@accelerate
def test_accelerate_on_one_thread_in_regions():
    D = numeric_design()
    old = XtX.options(threads=2)
    try:
        ops = operations(D)
        _core.accelerate_state()
        for name in NAMES:
            ops[name]()
            # (kept to one thread in the kernel; this thread's setting is given back)
            assert _core.accelerate_state() == (False, True), name
        check_quadratic_threads(D)
        assert _core.accelerate_state() == (False, True)
        ops["crossprod"]()
        assert _core.accelerate_state() == (False, False)
    finally:
        XtX.options(**old)
