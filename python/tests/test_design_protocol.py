import numpy as np
import pandas as pd
import pytest

import XtX
from _frames import design_matrix


def test_small_subset_memory(monkeypatch):
    D = XtX.from_array(np.ones((1000, 1)))
    arange = np.arange

    def limited(*args, **kwargs):
        assert len(range(*args)) <= 10
        return arange(*args, **kwargs)

    monkeypatch.setattr(np, "arange", limited)
    for i in (slice(10), slice(None, -11, -1), -1, [0, -1, 3]):
        np.testing.assert_array_equal(D[i].to_numpy(), np.atleast_2d(D.to_numpy()[i]))


def test_subset_reuses_variables():
    D = design_matrix("~ x * f", pd.DataFrame({"x": [1., 2., 3.], "f": list("aba")}))
    sub = D[[2, -2, 2]]
    np.testing.assert_array_equal(sub.to_numpy(), D.to_numpy()[[2, 1, 2]])
    components = [c for t in sub._structure.terms for c in t.components]
    for kind, field in [("n", "values"), ("f", "codes")]:
        first, second = [getattr(c, field) for c in components if c.kind == kind]
        assert first is second
    for i in (3, -4, np.uint64(2**64 - 1), [True], [[0]], [0.5]):
        with pytest.raises(IndexError):
            D[i]


def test_array_copy():
    X = np.asfortranarray(np.arange(6.).reshape(3, 2))
    D = XtX.from_array(X)
    for obj in (D, D.T):
        assert np.shares_memory(obj.__array__(copy=False), X)
        assert not np.shares_memory(obj.__array__(copy=True), X)
        with pytest.raises(ValueError):
            obj.__array__(dtype=np.float32, copy=False)
    structured = design_matrix("~ x", pd.DataFrame({"x": X[:, 0]}))
    for obj in (structured, structured.T, D * 2, (D * 2).T):
        with pytest.raises(ValueError):
            obj.__array__(copy=False)


@pytest.mark.parametrize("method", ["sum", "mean"])
def test_reduction_axes(method):
    X = np.arange(6.).reshape(3, 2)
    reduce = getattr(XtX.from_array(X), method)
    for axis in (-2, -1):
        np.testing.assert_allclose(reduce(axis), getattr(X, method)(axis))
    for axis in (2, -3):
        with pytest.raises(ValueError):
            reduce(axis)
    with pytest.raises(TypeError):
        reduce(1.0)
    with pytest.raises(ValueError, match="weights"):
        reduce(-1, weights=np.ones(3))


def test_type_checkers_read_the_annotations():
    from importlib.resources import files

    assert files("XtX").joinpath("py.typed").is_file()
