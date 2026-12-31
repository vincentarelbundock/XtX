"""Remote designs should not need a separate complete-row scan before products."""

import numpy as np
import pytest

import XtX


@pytest.fixture
def relation():
    duckdb = pytest.importorskip("duckdb")
    with duckdb.connect() as con:
        con.execute("CREATE TABLE t(x DOUBLE, y DOUBLE, g VARCHAR)")
        con.execute("INSERT INTO t VALUES (1, 2, 'b'), (NULL, 3, 'a'), (2, 4, 'a'), (3, NULL, 'b')")
        yield con.table("t")


def _make(relation, formula="~ x"):
    model_matrix = pytest.importorskip("formulaic").model_matrix
    return model_matrix(formula, relation, materializer=XtX.FormulaicMaterializer)


def _reads(d):
    """The statements that read the rows: of a relation, or of the table that it is."""
    return [q for q in d._log if "xtx_relation" in q or '"memory"."main".' in q]


def test_gram_supplies_count(relation, monkeypatch):
    monkeypatch.delenv("XTX_SQL_ROWS", raising=False)
    d = _make(relation, "y ~ x").rhs
    assert not any("COUNT(" in q or "DESCRIBE" in q for q in d._log)
    start = len(d._log)
    with XtX.design_fuse() as out:
        out.output(n=d.n, gram=d.crossprod(), rhs=d.T @ d.column("y"))
        assert len(d._log) == start
    np.testing.assert_array_equal(out["gram"], [[2, 3], [3, 5]])
    np.testing.assert_array_equal(out["rhs"], [6, 10])
    assert out["n"] == len(d) == d.n == 2
    assert len(d._log) == start + 2  # Gram and RHS, without a separate count


def test_count_fallback_and_filter(relation):
    d = _make(relation)
    start = len(d._log)
    with XtX.design_fuse() as out:
        out.output(n=d.n)
    assert out["n"] == d.n == len(d) == 3
    assert len(d._log) == start + 1
    filtered = d.filter(d.column("x") > 1)
    assert len(d._log) == start + 1
    filtered.crossprod()
    assert filtered.n == 2 and d.n == 3
    assert len(d._log) == start + 2


def test_factor_scan_counts_rows(relation):
    d = _make(relation, "~ g + x")
    assert not _reads(d)
    assert d.p == 3
    start = len(d._log)
    assert d.n == 3
    assert len(d._log) == start
    assert len(_reads(d)) == 1


@pytest.mark.parametrize("method", ["summary", "column_gram", "groups"])
def test_count_reused(relation, method):
    d = _make(relation)
    start = len(d._log)
    x = d.column("x")
    if method == "summary":
        assert x.sum() == 6
    elif method == "column_gram":
        np.testing.assert_equal(x.T @ x, 14)
    else:
        assert XtX.design_groups(d, "g").G == 2
    assert d.n == 3
    assert len(d._log) == start + 1

def test_count_used_by_another_result(relation):
    d = _make(relation)
    start = len(d._log)
    with XtX.design_fuse() as out:
        n = d.n
        out.output(average=d.crossprod() / n)
    np.testing.assert_allclose(out["average"], [[1, 2], [2, 14 / 3]])
    assert len(d._log) == start + 1


def test_augmented_intercept_and_nullable_response(relation):
    d = _make(relation)
    y = d.column("y")
    with XtX.design_fuse() as out:
        z = XtX.column_stack([d, y])
        out.output(gram=z.T @ z, n=d.n)
    assert out["n"] == 3
    np.testing.assert_allclose(out["gram"], [[3, 6, np.nan], [6, 14, np.nan], [np.nan] * 3])
    assert d._log[-1].count("COUNT(CAST(") == 1  # (only the response can be missing)


@pytest.mark.parametrize("include", [["w", "cluster"], "~ w + cluster", "w + cluster"])
def test_include_only_filters_rows(relation, include):
    model_matrix = pytest.importorskip("formulaic").model_matrix
    data = relation.query("d", """
        SELECT *, CASE WHEN x = 1 THEN 'NaN'::DOUBLE ELSE 1 END AS w,
               CASE WHEN x = 3 THEN NULL ELSE g END AS cluster FROM d
    """)
    d = model_matrix("~ x", data, materializer=XtX.FormulaicMaterializer,
                     materializer_params={"include": include})
    assert not _reads(d)
    assert d.p == 2 and d.columns == ["Intercept", "x"]
    assert not _reads(d)
    np.testing.assert_array_equal(d.crossprod(), [[1, 2], [2, 4]])
    assert d.n == 1
    assert len(_reads(d)) == 1


def test_deferred_layout_shared_with_filter(relation):
    d = _make(relation, "~ g + x")
    f = d.filter(d.column("x") > 2)
    assert not _reads(d)
    assert f.columns == d.columns == ["Intercept", "g[T.b]", "x"]
    assert tuple(d.model_spec.column_names) == tuple(d.columns)
    assert len(_reads(d)) == 1
    np.testing.assert_array_equal(f.crossprod(), np.outer([1, 1, 3], [1, 1, 3]))
    assert f.n == 1 and d.n == 3


def test_empty_factor_layout(relation):
    d = _make(relation.filter("false"), "~ g + x")
    with pytest.raises(ValueError, match="no rows"):
        d.crossprod()
