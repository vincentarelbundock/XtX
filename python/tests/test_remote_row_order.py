"""NumPy functions on remote columns: two queries can return the rows in different orders."""

import numpy as np
import pytest

duckdb = pytest.importorskip("duckdb", minversion="2.0")

import XtX  # noqa: E402
from _frames import design_matrix  # noqa: E402


@pytest.fixture
def columns():
    con = duckdb.connect()
    con.execute("CREATE TABLE t AS SELECT i, sin(i) AS y, 2 * sin(i) + 1 AS x, i % 50 AS k FROM range(500) r(i)")
    # (a grouped view has no order, whatever DuckDB's settings)
    con.execute("CREATE VIEW v AS SELECT k, sum(y) AS y, sum(x) AS x FROM t GROUP BY k")
    D = design_matrix("~ x", con, table="v")
    return D, D.column("y"), D.column("x")


def test_dot_is_the_product_of_the_columns(columns):
    _, y, x = columns
    assert np.dot(y, x) == pytest.approx(y @ x)


@pytest.mark.parametrize("f", [np.corrcoef, np.outer, lambda a, b: np.where(a > 0, b, 0.0),
                               lambda a, b: np.average(a, weights=b), lambda a, b: np.column_stack([a, b])])
def test_no_pairing_of_two_queries(columns, f):
    _, y, x = columns
    with pytest.raises(TypeError, match="own query"):
        f(y, x)


def test_functions_of_one_column(columns):
    D, y, _ = columns
    v = y.to_numpy()
    for f in (np.sum, np.mean, np.min, np.max, np.std, np.sort, lambda a: np.quantile(a, [0.1, 0.9]),
              lambda a: np.sum(np.clip(a, 0, 1)), np.shape):
        np.testing.assert_allclose(f(y), f(v), atol=1e-12)
    np.testing.assert_allclose(np.sum(D @ np.eye(2), axis=0), [50.0, D.column("x").sum()])


def test_rows_in_memory_do_not_match_remote_rows(columns):
    _, y, _ = columns
    E = XtX.from_array(np.ones((50, 1)))
    g = XtX.design_groups(E, np.arange(50) % 3)
    for f in (lambda: E.T @ y, lambda: (E - 2 * E).T @ y, lambda: E.crossprod(weights=y), lambda: E * y, lambda: E / y, lambda: g.T @ y,
              lambda: g.__rmul__(y), lambda: XtX.qr(E).coef(y), lambda: XtX.gram_operator(E, rhs=y),
              lambda: XtX.design_statistic(E, "sum", weights=y)):
        with pytest.raises(TypeError, match="no order"):
            f()


def test_one_remote_column_is_read(columns):
    """Without rows to match, a remote column is a matrix like another."""
    D, y, _ = columns
    Z = XtX.column_stack([D, y])
    values = np.sort(Z.to_numpy(), axis=0)
    np.testing.assert_array_equal(np.sort(XtX.from_array(Z).to_numpy(), axis=0), values)
    np.testing.assert_allclose(XtX._diagonals.gram_diagonal(Z), (values**2).sum(axis=0))
    assert XtX.design_finite(y)
