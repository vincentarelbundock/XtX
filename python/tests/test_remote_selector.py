"""Selecting all SQL design columns needs no dense identity coefficients."""

import numpy as np
from numpy.testing import assert_array_equal as same
import pytest
from formulaic import model_matrix

import XtX
from XtX import _core
from _frames import design_matrix, duckdb


@pytest.fixture
def con():
    old = XtX.options(threads=1)
    try:
        with duckdb.connect() as db:
            db.execute("SET threads = 1")
            db.execute("""CREATE TABLE d AS SELECT i AS id, i - 8 AS x, i % 5 - 2 AS w,
                          'f' || (i % 11) AS f, 'h' || (i % 2) AS h FROM range(33) t(i)""")
            yield db
    finally:
        XtX.options(**old)


def values(z):
    names = [f"v{i}" for i in range(z.k)]
    return z.to_frame(keep="id", nm=names).set_index("id").sort_index().to_numpy()


@pytest.mark.parametrize("formula", ["~ f * x + f:h", "~ 0 + x"])
def test_all_columns_in_order_without_an_identity(con, monkeypatch, formula):
    frame = con.execute("SELECT * FROM d ORDER BY id").df()
    ref = model_matrix(formula, frame)
    D = design_matrix(formula, con, table="d")
    assert D.columns == list(ref.columns)
    w = D.column("w")

    def no_identity(*args, **kwargs):
        pytest.fail("constructed an identity matrix to select SQL columns")

    with monkeypatch.context() as m:
        m.setattr(np, "eye", no_identity)
        plain = XtX.column_stack([D])
        scaled = XtX.column_stack([D * w])
    same(values(plain), np.asarray(ref))
    same(values(scaled), frame.w.to_numpy()[:, None] * np.asarray(ref))


def test_predictions_with_repeated_and_dense_coefficients(con):
    frame = con.execute("SELECT * FROM d ORDER BY id").df()
    formula = "~ f * x"
    D = design_matrix(formula, con, table="d")
    take = [D.p - 1, 0, D.p - 1]
    B = np.zeros((D.p, len(take)))
    B[take, np.arange(len(take))] = 1.
    ref = np.asarray(model_matrix(formula, frame))
    same(values(D @ B), ref[:, take])
    B[:, 0] = np.arange(D.p)
    same(values(D @ B), ref @ B)


def test_dense_contrasts_keep_signed_and_empty_columns(con):
    # Exercise the table form of a contrast without relying on a formula
    # frontend to support this particular encoding on a database.
    frame = con.execute("SELECT * FROM d ORDER BY id").df()
    formula = "~ 0 + f"
    D = design_matrix(formula, con, table="d")
    coding = np.arange(D.p**2, dtype=float).reshape(D.p, D.p) % 5 - 2
    coding[:, :2] = 0
    coding[:2, 1] = [1, -1]
    term = D._terms[0]
    term[6][term[2].index(0)] = coding
    same(values(XtX.column_stack([D])), np.asarray(model_matrix(formula, frame)) @ coding)


@pytest.mark.parametrize("mapped", [False, True])
def test_zero_contrast_keeps_its_numeric_multiplier(con, mapped):
    con.execute("""CREATE TABLE t AS SELECT * FROM
                   (VALUES (1, 'a', 2.), (2, 'b', 'Infinity'::DOUBLE)) v(id, h, x)""")
    D = design_matrix("~ 0 + h:x", con, table="t")
    # The first column is zero at both levels. It still reads x, so
    # its second row is 0 * Inf. Both levels activate the second column.
    coding = (np.array([1, 1], dtype=np.int32), 2) if mapped else np.array([[0., 1.], [0., 1.]])
    term = D._terms[0]
    term[6][term[2].index(0)] = coding
    same(values(XtX.column_stack([D])), [[0., 2.], [np.nan, np.inf]])


def test_selector_checks_levels_at_read_time(con):
    D = design_matrix("~ f * x", con, table="d")
    columns = XtX.column_stack([D])
    con.execute("UPDATE d SET f = 'new' WHERE id = 5")
    with pytest.raises(ValueError, match="not one of its levels"):
        values(columns)


def test_implicit_width_requires_selector_mode_and_matches_description(con):
    D = design_matrix("~ 0 + x", con, table="d")
    assert D.p == 1
    args = (D._desc, [None], [False], [None], D._terms)
    for width, select in [(1, False), (True, True), (0, True), (-1, True), (2, True), (2**31, True)]:
        with pytest.raises((ValueError, OverflowError)):
            _core.sql_predict(*args, width, select)


def test_single_grouping_set_needs_no_integer_mask():
    # The joint term covers the marginal. Only the first factor has
    # multiple levels, so all 31 keys fit the cell budget together.
    keys = list(range(1, 32))
    desc = ("SELECT * FROM data", "TRUE", [1]*31, [f"f{i}" for i in keys],
            [2]*31, [2] + [1]*30, [None]*31, [keys, [1]], [[], []],
            [[1.] + [2.]*30, [1.]], [2, 2])
    _, sql, masks, *_ = _core.sql_request(desc, "colsums", (None, None), "duckdb")
    assert len(sql) == 1
    assert masks == [[]]


def test_large_enum_needs_no_remapping_when_levels_match():
    n = 65537
    desc = ("SELECT * FROM data", "TRUE", [1], ["f"], [2], [n], [None],
            [[1]], [[]], [[1.]], [1])
    terms = [(0, 1, [0], [0], [n], [1], [np.arange(n, dtype=float).reshape(n, 1)], None)]
    levels = list(map(str, range(n)))
    for dictionary in (levels, levels[::-1]):
        _, joins = _core.sql_predict(desc, [levels], [True], [dictionary], terms, 1, True)
        assert ("enum_code(" in joins) == (dictionary == levels)
        assert "list_extract(" not in joins
