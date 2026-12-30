"""Ctrl+C, and any other signal with a handler, inside a kernel of the C core."""

import signal
import time

import numpy as np
import pytest

import XtX
from XtX import _core


class Stop(Exception):
    pass


def _long_product():
    """A product of one thread in the row kernel (the values are too large for the other) that takes 0.4 s or more."""
    rng, n = np.random.default_rng(1), 200_000
    while True:
        D = XtX.from_blocks([dict(names=["1"])] + [
            dict(names=[f"g{k}_{j}" for j in range(1, 60)], positions=range(1, 60), codes=rng.integers(0, 60, n))
            for k in range(8)], n=n)
        D = np.full(n, 1e200) * D
        start = time.perf_counter()
        D.crossprod()
        if time.perf_counter() - start > 0.4:
            return D
        n *= 2


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="no interval timer")
def test_a_signal_handler_runs_inside_a_kernel():
    old = XtX.options(threads=1)
    try:
        D = _long_product()
        small = XtX.from_array(np.arange(12.0).reshape(6, 2))
        expected, calls = small.crossprod(), []

        def handler(*_):  # it computes with XtX inside of the kernel that it interrupts, then stops it
            calls.append(np.array_equal(small.crossprod(), expected))
            if len(calls) == 3:  # (after a kernel that does not look for signals, there is one call)
                signal.setitimer(signal.ITIMER_REAL, 0)  # (or a slow machine has another signal before pytest.raises() ends)
                raise Stop

        before = signal.signal(signal.SIGALRM, handler)
        try:
            signal.setitimer(signal.ITIMER_REAL, 0.02, 0.02)
            with pytest.raises(Stop):
                D.crossprod()
                signal.setitimer(signal.ITIMER_REAL, 0)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, before)
        assert calls == [True] * 3
        np.testing.assert_array_equal(small.crossprod(), expected)
    finally:
        XtX.options(**old)


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="no interval timer")
def test_a_short_and_wide_matrix_looks_for_signals():
    # one block of rows, with many more columns than between two checks, and products that take their time
    n = 1024
    x = np.asfortranarray(np.random.default_rng(1).normal(size=(n, 200)))
    one = np.ones(n)
    D = _core.Design(n, 40_000, [(0, 40_000, [("n", 0, x), ("n", 1, x)] + [("n", 2, one)] * 25)])
    old, calls = XtX.options(threads=1), []
    before = signal.signal(signal.SIGALRM, lambda *_: calls.append(1))
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.002, 0.002)
        X = _core.fill(D, 1)
        signal.setitimer(signal.ITIMER_REAL, 0)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)
        XtX.options(**old)
    assert len(calls) > 1  # (one: a signal that waited for the end)
    np.testing.assert_array_equal(X[:, 201], x[:, 1] * x[:, 1])
