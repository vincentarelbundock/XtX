"""What a function that takes a matrix, a variable or a number of rows accepts, and what it says of the rest."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from formulaic import model_matrix

import XtX

from _frames import design_matrix


def _frame():
    return pd.DataFrame({"y": [1.0, 2, 4, 3, 6, 5], "x": [1.0, np.nan, 3, 4, 5, 2], "f": list("abcabc"),
                         "firm": pd.Categorical(["u", "v", "w", "v", "u", "w"], ["w", "v", "u", "t"]),
                         "year": [2001, 2001, 2001, 2000, 2000, 2000]})


# from_array()


def test_from_array_returns_a_design_as_it_is():
    d = _frame()
    m = model_matrix("~ x + f", d, materializer=XtX.FormulaicMaterializer)  # formulaic's wrapper of a design
    D = XtX.from_array(m)
    assert type(D) is XtX.Design and D.structured and D is m.__wrapped__
    s = np.arange(1.0, D.n + 1)
    for x in (D, s * D, s * D - D, D[:, ["x", "f[T.b]"]], (s * D - D)[:, 1:], D[1:3]):
        assert XtX.from_array(x) is x
    # (a transpose is a matrix like another)
    np.testing.assert_array_equal(XtX.from_array(D.T), np.asarray(D).T)


def test_from_array_returns_a_remote_design_as_it_is():
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect()
    con.register("t", _frame())
    R = design_matrix("~ x + f", con, table="t")
    assert type(XtX.from_array(R)) is XtX.RemoteDesign
    S = R.column("x") * R
    assert XtX.from_array(S) is S
    with pytest.raises(NotImplementedError, match="needs a design in memory"):
        XtX.gram_operator(R)


def test_from_array_names_are_for_a_matrix():
    D = design_matrix("~ x", _frame())
    with pytest.raises(TypeError, match="a design has names"):
        XtX.from_array(D, names=["a", "b"])


def test_functions_take_what_from_array_takes():
    D = design_matrix("~ x + f", _frame())
    X = np.asarray(D)
    s = np.arange(1.0, D.n + 1)
    y = np.array([1.0, -1, 2, 0, 3])
    for x, a in ((s * D - D, s[:, None] * X - X), (D[:, ["f[T.b]", "x"]], X[:, [2, 1]]), (s * D, s[:, None] * X)):
        q = XtX.qr(x)
        np.testing.assert_allclose(q.fitted(y), a @ np.linalg.lstsq(a, y, rcond=None)[0], atol=1e-12)
        assert q.design.columns == x.columns
        np.testing.assert_array_equal(XtX.design_statistic(x, "max"), a.max(0))
        np.testing.assert_allclose(XtX.design_statistic(x, "sum"), a.sum(0))
        np.testing.assert_allclose(XtX.gram_operator(x).mult(np.ones(x.p)), a.T @ a @ np.ones(x.p))


# Names of variables in `by` and `key`


def _same_groups(a, b):
    np.testing.assert_array_equal(a.codes, b.codes)
    assert list(a.levels) == list(b.levels)
    for k in a.levels:
        assert a.levels[k].tolist() == b.levels[k].tolist()


BACKENDS = {"pandas": lambda d: d, "polars": lambda d: pytest.importorskip("polars").from_pandas(d),
            "pyarrow": lambda d: pytest.importorskip("pyarrow").Table.from_pandas(d)}


@pytest.mark.parametrize("backend", BACKENDS)
def test_names_find_the_variables_of_the_data(backend):
    # `firm` and `year` are not in the formula, and the second row is dropped
    d = _frame()
    if backend != "pandas":
        pytest.importorskip("pyarrow")
    D = model_matrix("~ x + f", BACKENDS[backend](d), materializer=XtX.FormulaicMaterializer)
    kept = d[d.x.notna()]
    _same_groups(XtX.design_groups(D, "year"), XtX.design_groups(D, kept["year"]))
    _same_groups(XtX.design_groups(D, ["year", "f"]), XtX.design_groups(D, kept[["year", "f"]]))
    firm = XtX.design_groups(D, "firm")
    # (the order of the categories; that of polars is their order of appearance)
    assert firm.levels["firm"].tolist() == (["u", "w", "v"] if backend == "polars" else ["w", "v", "u"])
    assert firm.levels["firm"][firm.codes - 1].tolist() == kept.firm.tolist()
    for stat in ("sum", "mean", "max", "sd"):
        a, b = XtX.design_statistic(D, stat, by="firm"), XtX.design_statistic(D, stat, by=kept.firm)
        assert a.index.tolist() == b.index.tolist() == ["u", "v", "w"]
        np.testing.assert_array_equal(a.values, b.values)
    np.testing.assert_array_equal(D.crossprod(by="firm"), D.crossprod(by=kept.firm))


def test_names_follow_the_rows_and_columns_of_the_design():
    d = _frame()
    D = XtX.from_array(design_matrix("~ x + f", d))
    kept = d[d.x.notna()].reset_index()
    s, i = np.arange(1.0, D.n + 1), [4, 0, 2]
    _same_groups(XtX.design_groups((s * D)[i], "year"), XtX.design_groups(D[i], kept.year[i]))
    for x in (s * D, D[:, ["x"]], s * D - D, (s * D - D)[:, ["x"]]):
        for stat in ("sum", "max"):
            np.testing.assert_array_equal(XtX.design_statistic(x, stat, by="firm").values,
                                          XtX.design_statistic(x, stat, by=kept.firm).values)
    # new data have variables of their own, and take the levels of the first grouping
    g = XtX.design_groups(D, "firm")
    new = design_matrix(D, d[::-1].assign(x=1.0))
    np.testing.assert_array_equal(XtX.design_groups(new, "firm", levels=g.levels).codes, [1, 3, 2, 1, 2, 3])


def test_a_name_in_a_difference_means_the_same_in_both_designs():
    d = _frame().assign(x=1.0)
    d.loc[2, "year"] = np.nan  # (a missing value is one in both: an error of its own)
    D0 = design_matrix("~ x + f", d)
    D1 = design_matrix(D0, d.assign(x=d.x + 1))
    np.testing.assert_array_equal(XtX.design_statistic(D1 - D0, "sum", by="firm").values[:, 1], [2, 2, 2])
    with pytest.raises(ValueError, match="missing values"):
        XtX.design_statistic(D1 - D0, "sum", by="year")
    D1 = design_matrix(D0, d.assign(firm="u"))
    with pytest.raises(ValueError, match="`firm` differs between the data of the two designs"):
        XtX.design_statistic(D1 - D0, "sum", by="firm")
    assert XtX.design_statistic(D1 - D0, "sum", by=XtX.design_groups(D0, "firm")).values.shape == (3, D0.p)


def test_a_name_that_is_not_found():
    d = _frame()
    D = design_matrix("~ x", d)
    X = XtX.from_array(np.eye(3))
    for f, what in ((lambda x: XtX.design_statistic(x, "sum", by="nope"), "by"),
                    (lambda x: XtX.design_statistic(x, "max", by="nope"), "by"),
                    (lambda x: x.crossprod(by="nope"), "by"), (lambda x: XtX.design_groups(x, "nope"), "key"),
                    (lambda x: XtX.design_groups(x, ["nope", "x"]), "key")):
        with pytest.raises(ValueError, match=f"`{what}`: `nope` is not a variable of the data"):
            f(D)
        with pytest.raises(ValueError, match=f"`{what}`: this design has no data where `nope` could be found"):
            f(X)
    # labels as values are in an array: a list of strings has names, whatever the number of rows
    with pytest.raises(ValueError, match="no data where `a` could be found"):
        XtX.design_groups(X, ["a", "b", "a"])
    assert XtX.design_groups(X, np.array(["a", "b", "a"])).codes.tolist() == [1, 2, 1]


def test_the_same_names_work_in_memory_and_in_a_database():
    duckdb = pytest.importorskip("duckdb")
    d = _frame().assign(firm=list("uvwvuw"))
    con = duckdb.connect()
    con.register("t", d)
    D, R = design_matrix("~ x + f", d), design_matrix("~ x + f", con, table="t")
    a, b = (XtX.design_statistic(x, "mean", by="firm") for x in (D, R))
    np.testing.assert_allclose(a.values, b.values)
    assert a.levels.keys() == b.levels.keys() and a.index.tolist() == b.index.tolist()
    g, h = (XtX.design_groups(x, "firm") for x in (D, R))
    assert g.levels.keys() == h.levels.keys()
    np.testing.assert_allclose(g.T @ D, h.T @ R)


# Messages


def test_length_errors_say_what_was_given_and_what_to_do():
    d = _frame()
    D = XtX.from_array(design_matrix("~ x + f", d))  # (5 of the 6 rows)
    g, C = XtX.design_groups(D, "year"), D - 2 * D
    column = r"per row of the design: 5, not 6\. If rows with missing values were dropped, `D.column\(\"name\"\)` reads"
    for x in (D, C, D[:, ["x"]]):
        for f, what in ((lambda: x.crossprod(weights=d.y), "`weights`"), (lambda: x.sum(weights=d.y), "`weights`"),
                        (lambda: XtX._diagonals.gram_diagonal(x, weights=d.y), "`weights`"), (lambda: x.T @ d.y, "`Y`"),
                        (lambda: XtX.design_statistic(x, "sum", weights=d.y), "`weights`"), (lambda: d.y * x, "A design"),
                        (lambda: XtX.qr(x).coef(d.y), "`y`"), (lambda: g.T @ d.y, "`Y`")):
            with pytest.raises(ValueError, match=f"^{what} (must|can only) .*{column}"):
                f()
        for stat in ("sum", "max"):
            with pytest.raises(ValueError, match='^`by` must have one value .*: 5, not 6.* `by="name"` reads'):
                XtX.design_statistic(x, stat, by=d.firm)
    for key in (d.firm, d.year, [d.firm, d.year]):
        with pytest.raises(ValueError, match='^`key`: variable `(firm|year)` .*: 5, not 6.* `key="name"` reads'):
            XtX.design_groups(D, key)
    with pytest.raises(ValueError, match=r"5, not an array of shape \(6, 1\)"):
        D.T @ d[["y"]]
    with pytest.raises(ValueError, match=r"5, not a single number"):
        D.T @ 1.0


def test_a_name_where_numbers_are_needed():
    D = design_matrix("~ x", _frame())
    for f, what in ((lambda: D.crossprod(weights="y"), "`weights`"), (lambda: D.T @ "y", "`Y`"),
                    (lambda: XtX.qr(D).coef("y"), "`y`"), (lambda: "y" * D, "The scale"),
                    (lambda: XtX.design_statistic(D, "mean", weights="y"), "`weights`")):
        with pytest.raises(ValueError, match=rf"^{what} must hold real numbers, not the string 'y'\. `D.column\('y'\)` gives"):
            f()


def test_dir_shows_the_materializer_of_formulas(monkeypatch):
    assert "FormulaicMaterializer" in dir(XtX) and set(XtX.__all__) < set(dir(XtX))
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)  # (formulaic is not installed)
    assert "FormulaicMaterializer" not in dir(XtX)


# The function of the guide that takes any input


def test_the_function_of_the_guide_for_any_input():
    guide = (Path(__file__).resolve().parents[2] / "website/python.typ").read_text()
    source = re.search(r"```python\n(def clustered\(.*?)\n\n", guide, re.S).group(1)
    ns = {"np": np, "XtX": XtX}
    exec(source, ns)
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"x": rng.normal(size=300), "f": rng.choice(list("abcde"), 300), "firm": rng.integers(0, 40, 300)})
    d["y"] = d.x + rng.normal(size=300)
    F = model_matrix("~ x * f", d)
    X, y = F.to_numpy(), d.y.to_numpy()
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    bread, S = np.linalg.inv(X.T @ X), pd.DataFrame((y - X @ beta)[:, None] * X).groupby(d.firm).sum().to_numpy()
    se = np.sqrt(np.diag(bread @ S.T @ S @ bread))
    M = model_matrix("y ~ x * f", d, materializer=XtX.FormulaicMaterializer)
    for x in (X, np.asfortranarray(X), F, pd.DataFrame(F), M.rhs, XtX.from_array(M.rhs), M.rhs[:, :]):
        for y_ in (y, d.y, M.lhs):
            got = ns["clustered"](x, y_, d.firm)
            np.testing.assert_allclose(got[0], beta)
            np.testing.assert_allclose(got[1], se)
    np.testing.assert_array_equal(ns["clustered"](M.rhs, y, "firm")[1], ns["clustered"](M.rhs, y, d.firm)[1])
