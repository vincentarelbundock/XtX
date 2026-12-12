"""Remote designs on columns with hostile names: a column name is always a quoted identifier, never SQL (kata hpmx)."""

import numpy as np
import pandas as pd
import pytest

import XtX
from XtX import _core

duckdb = pytest.importorskip("duckdb")


@pytest.fixture
def con():
    c = duckdb.connect()
    yield c
    c.close()


def test_embedded_nul_is_refused(con):
    # a C string ends at the NUL: "a\0b" would be quoted as a, another column
    with pytest.raises(ValueError, match="null character"):
        _core.sql_quote(None, ["a\0b"])
    d = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "x": [1.0, 3.0, 2.0, 5.0], "a": [9.0, 9.0, 9.0, 9.0]})
    con.register("d", d)
    con.execute('CREATE TABLE t AS SELECT *, x * 2 AS "a\0b" FROM d')
    D = XtX.design_matrix("y ~ x", con, table="t")
    with pytest.raises(ValueError, match="null character"):
        D.crossprod(weights="a\0b")
