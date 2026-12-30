"""The name of a column, plain, a keyword or with quotes, changes neither the results nor the work of a block."""

import numpy as np
import pandas as pd
import pytest

import XtX
from XtX import _core
from _frames import design_matrix

duckdb = pytest.importorskip("duckdb")


def test_squares_do_not_depend_on_the_name():
    y = np.array([1.0, 2.0, 4.0, 8.0])
    x = np.arange(1.0, 5.0)
    names = ["yy", "year", "my y", 'a"b']
    d = pd.DataFrame({"x": x, **dict.fromkeys(names, y)})
    sums = []
    with duckdb.connect() as con:
        con.register("d", d)
        for name in names:
            D = design_matrix("~ x", con, table="d")
            v = D.column(name)
            D._log.clear()
            with XtX.design_fuse() as out:
                out.output(xy=D.T @ v, squares=(v**2).sum(), yy=v @ v, total=v.sum())
            np.testing.assert_allclose(out["xy"], [y.sum(), x @ y])
            np.testing.assert_allclose([out["squares"], out["yy"], out["total"]], [y @ y, y @ y, y.sum()])
            sums.append(D._log[-1].upper().count("SUM("))
    assert sums[0] > 0 and sums == sums[:1] * len(names)


def test_only_one_column_is_repeated():
    for e in ('CAST(s."a""b" AS DOUBLE)', '((CAST(s."x" AS DOUBLE)))'):
        assert _core.sql_is_column(e)
    for e in ('CAST(s."a" AS DOUBLE) + CAST(s."b" AS DOUBLE)', 'CAST(s."a" AS VARCHAR)', "random()", 'CAST(s."a', "", "(("):
        assert not _core.sql_is_column(e)
