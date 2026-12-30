"""SQLite: an expression in a view or in CREATE TABLE AS makes a column without a declared type, that of its first value."""

import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pytest

import XtX
from _frames import design_matrix

SELECT = ("SELECT id, x * 1.0 AS x, k + 0 AS k, f || '' AS f, y > 1 AS big, y, "
          "CASE WHEN id > 5 THEN 0.5 ELSE 1 END AS half, NULL AS none, CAST(f AS BLOB) AS raw FROM typed")


@pytest.fixture
def data():
    return pd.DataFrame({
        "id": range(1, 9), "x": [None, None, 1.5, -2, 3, 0, 1, 1], "k": [None, 1, 2, 3, 4, 5, 6, 7],
        "f": [None, None, "b", "a", "A", "b", "1", "a"], "y": np.arange(1, 9) / 4})


@pytest.fixture
def con(data):
    with closing(sqlite3.connect(":memory:")) as c:
        data.to_sql("typed", c, index=False)
        c.execute("CREATE TABLE copy AS " + SELECT)
        c.execute("CREATE VIEW sight AS " + SELECT)
        yield c


@pytest.mark.parametrize("table", ["typed", "copy", "sight"])
@pytest.mark.parametrize("formula, used", [
    ("~ x", "x"), ("~ k", "k"), ("~ f", "f"), ("~ x * f + k", "xfk"), ("~ big + half", ""), ("~ f:half", "f")])
def test_a_column_without_a_type(con, data, table, formula, used):
    if table == "typed" and "half" in formula:
        pytest.skip("not a column of this table")
    # (half: whole numbers first, then others)
    data["big"], data["half"] = (data["y"] > 1).astype(int), np.where(data["id"] > 5, 0.5, 1)
    data = data.dropna(subset=list(used))
    D, M = design_matrix(formula, con, table=table), design_matrix(formula, data)
    assert D.columns == M.columns
    np.testing.assert_allclose(D.crossprod(), M.crossprod())
    np.testing.assert_allclose(D.T @ "y", M.T @ data["y"].to_numpy())


@pytest.mark.parametrize("table", ["typed", "copy", "sight"])
def test_text_without_a_type_is_the_key_of_a_group(con, data, table):
    data = data.dropna(subset=["f"])
    got = XtX.design_statistic(design_matrix("~ f + y", con, table=table), "sum", by="f")
    want = XtX.design_statistic(design_matrix("~ f + y", data), "sum", by=data["f"].to_numpy())
    got, want = (pd.DataFrame(s.to_numpy(), index=s.index, columns=s.columns) for s in (got, want))
    pd.testing.assert_frame_equal(got.sort_index(), want.sort_index())


def test_a_column_without_a_value(con):
    """No value, no type: numeric, and no row is complete."""
    assert design_matrix("~ none", con, table="copy").shape[0] == 0
    with pytest.raises(Exception):
        design_matrix("~ raw", con, table="copy").crossprod()
