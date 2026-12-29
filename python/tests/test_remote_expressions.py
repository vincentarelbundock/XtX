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


def test_nested_log_guards_do_not_repeat_the_inner_sql():
    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT * FROM (VALUES (20.), (100.), (1000.)) t(x)")
        design = design_matrix("~ x", con, table="d")
        arg = "x"
        expected = np.array([20., 100., 1000.])
        for _ in range(7):
            arg = f"log(1 + {arg})"
            expected = np.log(1 + expected)
        column = design.column(arg)
        assert len(column._sql[0]) < 3000
        np.testing.assert_allclose(np.sort(np.asarray(column)), expected)
