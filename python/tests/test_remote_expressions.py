"""Numeric formula expressions on missing values and nested domain guards."""

import numpy as np
import pytest

from _frames import design_matrix

duckdb = pytest.importorskip("duckdb")


@pytest.mark.parametrize("expression", ["x ** 0", "1 ** x", "x ** y"])
def test_power_identities_with_nulls(expression):
    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT * FROM (VALUES (1, NULL), (NULL, 0), (-3, 2), (2, 0)) t(x,y)")
        d = con.execute("SELECT * FROM d").df().astype(float)
        formula = f"~ I({expression})"
        remote = design_matrix(formula, con, table="d")
        memory = design_matrix(formula, d)
        assert remote.shape == memory.shape == (4, 2)
        np.testing.assert_allclose(remote.crossprod(), memory.crossprod())


def test_column_powers_and_comparisons_are_numpy_s():
    """At the infinities R's rules differ (its (-Inf)^2.5 is NaN), and SQL compares nothing with NULL."""
    x = np.array([1., -1., -1., -np.inf, -np.inf, 2., -2., 0., np.nan, np.nan, 4., 1.])
    p = np.array([2., np.inf, -np.inf, .5, 2.5, 3., .5, -1., 0., 2., np.nan, np.nan])
    with duckdb.connect() as con:
        con.execute("CREATE TABLE d(i INTEGER, x DOUBLE, p DOUBLE)")
        con.executemany("INSERT INTO d VALUES (?, ?, ?)", [(i, a, b) for i, (a, b) in enumerate(zip(x, p))])
        con.execute("UPDATE d SET x = NULL WHERE i = 8")
        D = design_matrix("~ i", con, table="d")
        a, b, i = (np.asarray(D.column(name)) for name in ("x", "p", "i"))
        u, v = D.column("x"), D.column("p")
        with np.errstate(all="ignore"):
            np.testing.assert_array_equal(i[np.isnan(a)], [8, 9])
            for got, want in ((u ** v, a ** b), (u ** 2, a ** 2), (u ** 1.5, a ** 1.5), (u ** 0, a ** 0), (2 ** v, 2 ** b),
                              (1 ** v, 1 ** b), (u ** np.inf, a ** np.inf), (u == v, a == b), (u != v, a != b),
                              (u < v, a < b), (u >= v, a >= b), (u > -np.inf, a > -np.inf), (u != 1, a != 1)):
                np.testing.assert_allclose(np.asarray(got), want)


def test_nested_log_guards_do_not_repeat_the_inner_sql():
    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT * FROM (VALUES (20.), (100.), (1000.)) t(x)")
        design = design_matrix("~ x", con, table="d")
        arg = "x"
        z = design.column(arg)
        expected = np.array([20., 100., 1000.])
        for _ in range(7):
            z = np.log(1 + z)
            arg = f"log(1 + {arg})"
            expected = np.log(1 + expected)
        for column in (design.column(arg), z):
            assert len(column._sql[0]) < 3000
            np.testing.assert_allclose(np.sort(np.asarray(column)), expected)
