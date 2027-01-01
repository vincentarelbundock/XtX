"""A Gram diagonal reduces the selected columns in the requested order."""
import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix

import XtX
from XtX import _core
from XtX._algebra import _jspec


def test_selected_diagonal_keeps_order_without_expanding_the_parent(monkeypatch):
    m = np.arange(12., dtype=float).reshape(3, 4)
    X = XtX.from_array(m)
    original = _core.rows
    keep = [3, 0, 3]

    def rows(op, spec, *args):
        # Any native diagonal request should be bounded by the selection.
        result = original(op, spec, *args)
        if op == 6:
            assert result.size <= len(keep)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(_core, "rows", rows)
        patch.setattr(X, "to_numpy", lambda: pytest.fail("Expanded the parent design"))
        patch.setattr(X, "crossprod", lambda *args, **kw: pytest.fail("Computed the full Gram"))
        got = XtX.gram_diagonal(X[:, [-1, 0, -1]])
    np.testing.assert_array_equal(got, (m[:, keep] ** 2).sum(0))

    direct = XtX.DesignColumns(X, [-1, 0, -1])
    np.testing.assert_array_equal(XtX.gram_diagonal(direct), got)
    direct._cols = np.array([2**32, 0, 1], dtype=np.uint64)
    with pytest.raises(IndexError, match="Column"):
        XtX.gram_diagonal(direct)

    assert XtX.gram_diagonal(X[:, []]).shape == (0,)
    assert original(6, _jspec(X, []), None, None, 1, 1).shape == (0,)
    with pytest.raises(ValueError, match="weight"):
        XtX.gram_diagonal(X[:, []], weights=[1., 2.])
    for bad in (-1, X.p):
        with pytest.raises(IndexError, match="column"):
            original(6, _jspec(X, [bad]), None, None, 1, 1)
    with pytest.raises(ValueError, match="every column"):
        original(2, _jspec(X, keep), None, None, 1, 1)


def test_selected_gram_diagonal_residual_and_range():
    e = np.finfo(float).eps
    X = XtX.from_array([[np.nan, 3., 1.], [np.inf, 1., 0.]])
    w = np.array([1. + e, -(9. + 8. * e)])
    # 9 * (1 + e) - (9 + 8e) leaves precisely one epsilon.
    np.testing.assert_array_equal(XtX.gram_diagonal(X[:, [1, 2, 1, 1]], weights=w), [e, 1. + e, e, e])
    X = XtX.from_array(np.diag([1e-200, 1e200]))
    got = XtX.gram_diagonal(X[:, [1, 0, 1]], weights=[1e100, 1e-100])
    np.testing.assert_allclose(got, [1e300, 1e-300, 1e300], rtol=1e-15, atol=0.)


@pytest.mark.parametrize("w", [[1., -2., 3., 4.], [np.inf, 1., 1., 1.]])
def test_selected_gram_diagonal_scaled_difference(w):
    data = pd.DataFrame(dict(x=[2., 3., -1., 2.], f=pd.Categorical(list("abba"), categories=list("abc"))))
    D = design_matrix("~ x * f", data)
    E = design_matrix(D, data.assign(x=data.x + 1))
    scale = np.array([.5, -1., 2., 1.])
    J = scale * (2 * D - E)
    selected = J[:, ["x:f[T.b]", "Intercept", "f[T.c]", "x", "x:f[T.b]"]]
    x = data.x.to_numpy() - 1.
    xb = x * (data.f == "b").to_numpy()
    dense = scale[:, None] * np.column_stack((xb, np.ones(4), np.zeros(4), x, xb))
    with np.errstate(invalid="ignore"):
        ref = (np.asarray(w)[:, None] * dense ** 2).sum(0)
    np.testing.assert_array_equal(XtX.gram_diagonal(selected, weights=w), ref)
