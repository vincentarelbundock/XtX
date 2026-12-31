"""What the SQL must do, whatever its text: numbers and plans at the limits of their types."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix

duckdb = pytest.importorskip("duckdb")


@pytest.fixture
def con():
    with duckdb.connect() as c:
        c.execute("SET threads = 1")
        yield c


def test_more_factors_than_grouping_has_bits(con):
    """GROUPING() is an INTEGER, so that a statement has at most 30 keys."""
    r = np.random.default_rng(2)
    d = pd.DataFrame({f"f{i}": r.choice(["a", "b"], 100) for i in range(1, 34)})
    con.register("frame", d)
    con.execute("CREATE TABLE t AS SELECT * FROM frame")
    formula = "~ " + " + ".join(d.columns)
    np.testing.assert_allclose(design_matrix(formula, con, table="t").crossprod(), design_matrix(formula, d).crossprod())


def test_every_digit_of_a_coefficient(con):
    con.execute("CREATE TABLE t AS SELECT 1.0::DOUBLE AS x")
    b = 0.1 + 0.2  # (17 digits)
    assert np.ravel(np.asarray(design_matrix("~ 0 + x", con, table="t") @ np.array([b]))).tolist() == [b]


def test_a_weight_that_loses_bits_when_multiplied_first(con):
    """a b overflows, and w a is a subnormal number, of 5 bits: the weight goes with b."""
    con.execute("CREATE TABLE t AS SELECT 2 + pow(2::DOUBLE, -20) AS a, pow(2::DOUBLE, 1023) AS b, pow(2::DOUBLE, -1069) AS w")
    D = design_matrix("~ 0 + a + b", con, table="t")
    assert (D.T @ (D.column("w")[:, None] * D))[0, 1] == (2 + 2.0**-20) * 2.0**-46
