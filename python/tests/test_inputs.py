"""What a function that takes a matrix, a variable or a number of rows accepts, and what it says of the rest."""

import numpy as np
import pandas as pd
import pytest
from formulaic import model_matrix

import XtX

from _frames import design_matrix


def _frame():
    return pd.DataFrame({"y": [1.0, 2, 4, 3, 6, 5], "x": [1.0, np.nan, 3, 4, 5, 2], "f": list("abcabc"),
                         "firm": pd.Categorical(["u", "v", "w", "v", "u", "w"], ["w", "v", "u", "t"]),
                         "year": [2001, 2001, 2001, 2000, 2000, 2000]})


# from_array()


def test_from_array_returns_a_design_as_it_is():
    d = _frame()
    m = model_matrix("~ x + f", d, materializer=XtX.FormulaicMaterializer)  # formulaic's wrapper of a design
    D = XtX.from_array(m)
    assert type(D) is XtX.Design and D.structured and D is m.__wrapped__
    s = np.arange(1.0, D.n + 1)
    for x in (D, s * D, s * D - D, D[:, ["x", "f[T.b]"]], (s * D - D)[:, 1:], D[1:3]):
        assert XtX.from_array(x) is x
    # (a transpose is a matrix like another)
    np.testing.assert_array_equal(XtX.from_array(D.T), np.asarray(D).T)


def test_from_array_returns_a_remote_design_as_it_is():
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect()
    con.register("t", _frame())
    R = design_matrix("~ x + f", con, table="t")
    assert type(XtX.from_array(R)) is XtX.RemoteDesign
    S = R.column("x") * R
    assert XtX.from_array(S) is S
    with pytest.raises(NotImplementedError, match="needs a design in memory"):
        XtX.gram_operator(R)


def test_from_array_names_are_for_a_matrix():
    D = design_matrix("~ x", _frame())
    with pytest.raises(TypeError, match="a design has names"):
        XtX.from_array(D, names=["a", "b"])


def test_functions_take_what_from_array_takes():
    D = design_matrix("~ x + f", _frame())
    X = np.asarray(D)
    s = np.arange(1.0, D.n + 1)
    y = np.array([1.0, -1, 2, 0, 3])
    for x, a in ((s * D - D, s[:, None] * X - X), (D[:, ["f[T.b]", "x"]], X[:, [2, 1]]), (s * D, s[:, None] * X)):
        q = XtX.qr(x)
        np.testing.assert_allclose(q.fitted(y), a @ np.linalg.lstsq(a, y, rcond=None)[0], atol=1e-12)
        assert q.design.columns == x.columns
        np.testing.assert_array_equal(XtX.design_statistic(x, "max"), a.max(0))
        np.testing.assert_allclose(XtX.design_statistic(x, "sum"), a.sum(0))
        np.testing.assert_allclose(XtX.gram_operator(x).mult(np.ones(x.p)), a.T @ a @ np.ones(x.p))
