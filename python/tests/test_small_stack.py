"""The core keeps its buffers off the stack: threads of musl (Alpine) have 128 KB."""

import threading

import numpy as np
import pandas as pd
import pytest

import XtX
from _frames import design_matrix


@pytest.fixture
def small_stack():
    old = threading.stack_size(128 * 1024)
    yield
    threading.stack_size(old)


def _products(X, b, y):
    m = np.exp(X @ b)
    return dict(H=X.T @ (m[:, None] * X), s=X.T @ (y - m), v=np.sum(y * m))


@pytest.mark.parametrize("formula", ["~ x + z", "~ x * f"])
@pytest.mark.parametrize("by", [None, "g"])
def test_calls_from_a_thread_with_a_small_stack(small_stack, formula, by):
    rng = np.random.default_rng(1)
    n = 3000
    d = pd.DataFrame(dict(x=rng.normal(size=n), z=rng.normal(size=n), f=rng.choice(list("abc"), n)))
    X = design_matrix(formula, d)
    y, g = rng.normal(size=n), rng.integers(0, 5, n)
    b = np.full(X.shape[1], .1)
    step = XtX.design_prepare(_products, X, rows=("y",), by=None if by is None else XtX.design_groups(X, {"g": g}))
    out = {}

    def run():
        out["step"] = step(b=b, y=y)
        out["gram"] = X.T @ X
        out["score"] = X.T @ np.where(y > 2, np.inf, y)
        out["qr"] = XtX.qr(X).rank if hasattr(XtX, "qr") else 0

    worker = threading.Thread(target=run)
    worker.start()
    worker.join()
    want = step(b=b, y=y)
    for name in ("H", "s", "v"):
        np.testing.assert_allclose(out["step"][name], want[name], rtol=1e-12)
    np.testing.assert_allclose(out["gram"], X.T @ X, rtol=1e-12)
