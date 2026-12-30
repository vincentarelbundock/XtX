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
