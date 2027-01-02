"""A local fixed input is captured at bind time and converted on first use."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

import XtX
from XtX import _plan


@pytest.fixture(autouse=True)
def one_thread():
    previous = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**previous)


def _scores(X, y, u):
    return dict(saved=X.T @ y, live=X.T @ u)


@pytest.mark.parametrize("dtype", [np.int16, np.float32, np.bool_])
def test_concurrent_bindings_share_one_conversion(monkeypatch, dtype):
    X = np.array([[1., 2.], [1., 0.], [1., -3.], [1., 4.]])
    y = np.array([1, 0, -2, 3], dtype=dtype)[::-1]
    reference = X.T @ y.astype(float)
    u = np.arange(4.)
    casts = []
    convert = _plan._row_operand

    def record(value):
        if isinstance(value, np.ndarray) and value.dtype == dtype:
            casts.append(value.dtype)
        return convert(value)

    monkeypatch.setattr(_plan, "_row_operand", record)
    owner = XtX.design_own(X, fixed={"y": y})
    y[:] = 0
    plan = XtX.design_compile(_scores, fixed="y", rows="u", coefficients=None)
    steps = [plan.bind(owner), plan.bind(owner)]
    np.testing.assert_array_equal(steps[0](u=u, outputs="live")["live"], X.T @ u)
    assert not casts

    start = Barrier(2)

    def evaluate(step):
        start.wait(timeout=10)
        return step(u=u, outputs="saved")["saved"]

    with ThreadPoolExecutor(max_workers=2) as workers:
        for result in workers.map(evaluate, steps):
            np.testing.assert_array_equal(result, reference)
    u[:] *= -2
    both = plan.bind(owner)(u=u, outputs=("live", "saved"))
    assert list(both) == ["live", "saved"]
    np.testing.assert_array_equal(both["saved"], reference)
    np.testing.assert_array_equal(both["live"], X.T @ u)
    assert casts == [dtype]


def test_fixed_mask_survives_source_mutation_and_output_changes():
    X = np.array([[1., 2.], [1., -1.], [1., 4.]])
    y = np.ma.array([2, 3, 5], mask=[False, True, False])
    u = np.ma.array([4, 2, -1], mask=[False] * 3)
    step = XtX.design_prepare(_scores, X, fixed={"u": u, "y": y}, coefficients=None)
    y.mask[:] = False
    u.mask[:] = True
    u.data[:] = 0
    for _ in range(2):
        np.testing.assert_array_equal(step(outputs="live")["live"], [5., 2.])
        with pytest.raises(ValueError, match="non-finite"):
            step(outputs="saved")
