"""Shared group membership must not share mutable evaluation state."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

import XtX


@pytest.fixture(autouse=True)
def _threads():
    old = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**old)


def _moments(X, u, w):
    return dict(score=X.T @ u, gram=X.T @ (w[:, None] * X))


def _grouped_step():
    key = np.tile([1, 2], 16385)
    x = np.where(key == 1, 3., 2.**-80)
    g = XtX.design_groups(x[:, None], key)
    X = XtX.from_blocks([dict(names=["one"]), dict(names=["a", "b"], codes=g, values=[x])], n=len(x))
    step = XtX.design_prepare(_moments, X, coefficients=None, rows=("u", "w"), by=g)
    # Group 1 cancels to one row. In group 2 the weighted square is
    # subnormal and must be checked by exact replay.
    w = np.zeros_like(x)
    w[[0, len(x) // 2 - 1, -2]] = [2.**100, 1., -2.**100]
    w[1] = 2.**-900
    return step, np.ones_like(x), w


@pytest.mark.parametrize("threads", [1, 4])
def test_grouped_replay_preserves_selected_output_bits(threads):
    XtX.options(threads=threads)
    step, u, w = _grouped_step()
    u = np.sin(np.arange(len(u)))
    full = step(u=u, w=w)
    np.testing.assert_array_equal(full["gram"], [
        [[1., 3., 0.], [3., 9., 0.], [0., 0., 0.]],
        [[2.**-900, 0., 2.**-980], [0., 0., 0.], [2.**-980, 0., 2.**-1060]],
    ])
    for name in ("score", "gram"):
        only = step(u=u, w=w, outputs=name)[name]
        np.testing.assert_array_equal(only.view(np.uint64), full[name].view(np.uint64))


def test_concurrent_evaluations_share_one_grouped_step():
    step, u, w = _grouped_step()
    start = Barrier(2)

    def evaluate(k):
        start.wait(timeout=10)
        return step(u=k * u, w=k * w, outputs=None if k > 0 else ("gram", "score"))

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = list(workers.map(evaluate, [1., -2.]))
    for k, got in zip((1., -2.), results):
        np.testing.assert_array_equal(got["keys"], [1, 2])
        np.testing.assert_array_equal(got["score"], k * (len(u) // 2) * np.array([[1., 3., 0.], [1., 0., 2.**-80]]))
        np.testing.assert_array_equal(got["gram"][:, 0, 0], k * np.array([1., 2.**-900]))


def test_weighted_mean_codes_once(monkeypatch):
    key = np.array([20., 10., 20., 10., 30., 30.])
    X = np.arange(12.).reshape(6, 2)
    w = np.array([.5, 1., 1.5, 2.5, .25, .75])
    g = XtX.design_groups(X, key)
    numerator = XtX.design_statistic(X * w[:, None], "sum", by=g).values
    denominator = XtX.design_statistic(w[:, None], "sum", by=g).values
    code = XtX._core.key_groups
    calls = 0

    def count(keys):
        nonlocal calls
        calls += 1
        return code(keys)

    monkeypatch.setattr(XtX._core, "key_groups", count)
    for by, expected in ((key, 1), (key.tolist(), 1), (g, 0)):
        calls = 0
        got = XtX.design_statistic(X, "mean", by=by, weights=w)
        assert calls == expected
        np.testing.assert_array_equal(got.values, numerator / denominator)
