"""XtX designs from formulaic's own functions (XtX.FormulaicMaterializer)."""

import copy
import pickle
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from formulaic import Formula, model_matrix
from formulaic.errors import FormulaMaterializationError, FormulaMaterializerNotFoundError
from formulaic.materializers import FormulaMaterializer

import XtX

FORMULAS = ["x * f + g", "0 + f:x", "C(f, contr.sum) * z", "C(f, contr.poly) + C(g, contr.SAS)",
            "poly(z, 3) + scale(z):g",
            "bs(z, df=4) * f", "1", "np.log(z ** 2) + f:g", "z + 2:f"]


def make(n=200):
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"y": rng.normal(size=n), "x": rng.normal(size=n), "z": rng.normal(size=n),
                      "f": rng.choice(list("abc"), n), "g": rng.choice(list("uv"), n)})
    d.index = np.arange(n) * 10
    return d


def with_missing(d):
    d = d.copy()
    d.loc[d.index[[3, 9]], "x"] = np.nan
    return d


def xtx(formula, data, **kw):
    return model_matrix(formula, data, materializer=XtX.FormulaicMaterializer, **kw)


def same(m, ref):
    assert isinstance(m, XtX.Design) and type(m.__wrapped__) is XtX.Design
    np.testing.assert_array_equal(np.asarray(m), np.asarray(ref.to_numpy(), dtype=np.float64))
    assert m.columns == list(ref.columns) == list(m.model_spec.column_names)


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("kind", ["pandas", "polars"])
def test_model_matrix(formula, kind):
    data = make()
    if kind == "polars":
        from _frames import to_polars

        pytest.importorskip("polars")
        pytest.importorskip("pyarrow")  # formulaic's own matrix, the reference, needs it for polars factors
        data = to_polars(data)
    else:
        data = with_missing(data)
    m, ref = xtx(formula, data), model_matrix(formula, data)
    same(m, ref)
    # the spec gives designs of new data, also from the rows of a design, and formulaic's own spec can
    new = data[:7]
    for spec in (m.model_spec, m[:3].model_spec, ref.model_spec.update(materializer="XtX", output="XtX")):
        same(spec.get_model_matrix(new), ref.model_spec.get_model_matrix(new))
    # and to_formulaic() formulaic's matrix, with a spec for more of them
    f = m.to_formulaic()
    assert type(f.__wrapped__) is type(ref.__wrapped__) and f.model_spec.materializer == ref.model_spec.materializer
    assert type(f.model_spec.get_model_matrix(new).__wrapped__) is type(ref.__wrapped__)


def test_response_and_operations():
    d = with_missing(make())
    m, ref = xtx("y ~ x * f", d), model_matrix("y ~ x * f", d)
    same(m.rhs, ref.rhs)
    same(m.lhs, ref.lhs)
    assert m.rhs.index.equals(ref.rhs.index)
    X, y = ref.rhs.to_numpy(dtype=float), ref.lhs.to_numpy(dtype=float)[:, 0]
    np.testing.assert_allclose(m.rhs.crossprod(), X.T @ X, atol=1e-10)
    np.testing.assert_allclose(m.rhs.T @ y, X.T @ y, atol=1e-10)
    np.testing.assert_allclose(m.rhs @ np.ones(X.shape[1]), X.sum(1), atol=1e-10)
    np.testing.assert_allclose(XtX.design_statistic(m.rhs), X.sum(0), atol=1e-10)
    xb = m.rhs @ np.ones(X.shape[1])
    np.testing.assert_allclose(xb, X.sum(1), atol=1e-10)
    assert XtX.qr(m.rhs).rank == X.shape[1]
    np.testing.assert_allclose(np.asarray(m.lhs).reshape(-1), y)
    same(xtx(m.rhs.model_spec, d), ref.rhs)
    same(m.model_spec.get_model_matrix(d).rhs, ref.rhs)


def test_operators_do_not_form_the_matrix(monkeypatch):
    """The wrapper of formulaic gives numpy's functions and operators the design, not its dense matrix."""
    m = xtx("x * f", make())
    X, w = np.asarray(m), make().z.to_numpy()

    def dense(self, *args, **kwargs):
        raise AssertionError("dense")

    b = np.arange(X.shape[1])
    monkeypatch.setattr(XtX.Design, "to_numpy", dense)
    monkeypatch.setattr(XtX.Design, "__array__", dense)
    new = m.model_spec.get_model_matrix(make())
    g = XtX.design_groups(m, make().f)
    assert isinstance(w * m, XtX.Design) and isinstance(m - new, XtX.DesignCombination)
    for got, want in ((w @ m, w @ X), (np.dot(m, b), X @ b), (np.sum(m, axis=0), X.sum(0)), (np.mean(m), X.mean()),
                      ((w * m) @ b, w * (X @ b)), (m.T @ m, X.T @ X), (m.T @ new, X.T @ X), (new.crossprod(m), X.T @ X),
                      (g.T @ m, XtX.design_statistic(m, by=make().f).values), ((m - new) @ b, 0 * X[:, 0])):
        np.testing.assert_allclose(np.asarray(got), want, atol=1e-10)


def test_columns_on_the_rows_of_the_design():
    """Weights and offsets: D.column() has the rows that the formula keeps."""
    d = with_missing(make())
    d.loc[d.index[20], "y"] = np.nan
    m = xtx("y ~ x", d)
    keep = d.dropna().index
    assert m.rhs.index.equals(keep) and len(keep) == 197
    np.testing.assert_array_equal(m.rhs.column("z"), d.z[keep])
    np.testing.assert_array_equal(m.rhs.column("2 * z"), 2 * d.z[keep])


@pytest.fixture(scope="module", params=["table", "parquet", "path", "paths"])
def remote(request, tmp_path_factory):
    duckdb = pytest.importorskip("duckdb")
    d = with_missing(make())
    d.loc[d.index[20], "y"] = np.nan
    con = duckdb.connect()
    con.register("frame", d)
    con.execute("CREATE TABLE d AS SELECT * FROM frame")
    if request.param == "table":
        return d, con, {"materializer_params": {"table": "d"}}
    path = tmp_path_factory.mktemp("p") / "d.parquet"
    con.execute(f"COPY d TO '{path}' (FORMAT PARQUET)")
    return d, {"parquet": str(path), "path": path, "paths": [str(path)]}[request.param], {}


def test_remote(remote):
    d, src, kw = remote
    formula = "y ~ 0 + x * f + np.exp(z)"
    m, r = xtx(formula, d), xtx(formula, src, **kw)
    assert isinstance(r.rhs, XtX.RemoteDesign) and isinstance(r.lhs, XtX.RemoteColumn)
    assert r.rhs.shape == m.rhs.shape and r.lhs.shape == m.lhs.shape and r.rhs.columns == m.rhs.columns
    assert list(r.lhs.model_spec.column_names) == list(m.lhs.columns)
    np.testing.assert_allclose(r.rhs.crossprod(), m.rhs.crossprod())
    np.testing.assert_allclose(r.rhs.T @ r.lhs, m.rhs.T @ m.lhs)
    w = r.rhs.column("abs(z)")
    z = r.rhs.T @ (w * r.lhs)
    np.testing.assert_allclose(z, m.rhs.T @ (m.rhs.column("abs(z)")[:, None] * np.asarray(m.lhs)))
    assert isinstance(np.exp(r.lhs), XtX.RemoteColumn)
    np.testing.assert_allclose(np.sort(np.asarray(np.exp(r.lhs))[:, 0]), np.sort(np.exp(np.asarray(m.lhs)[:, 0])))
    g = XtX.design_groups(r.rhs, "g")
    np.testing.assert_allclose(g.T @ r.rhs, XtX.design_statistic(m.rhs, by=d.g[m.rhs.index]).values)
    # one-sided: the response is not read
    assert xtx("~ x", src, **kw).shape == (198, 2) == xtx("~ x", d).shape
    two = xtx("y + I(2 * y) ~ 1", src, **kw).lhs
    np.testing.assert_allclose(np.asarray(two)[:, 1], 2 * np.asarray(two)[:, 0])


def test_new_data_of_a_remote_design(remote):
    """To a data frame: the matrix of the design of the same rows in memory. To a database: an error, not a design
    with other columns."""
    d, src, kw = remote
    formula = "y ~ x * f + C(g) + np.exp(z)"
    m, r = xtx(formula, d), xtx(formula, src, **kw)
    new = make()[:9].assign(f="b", g="v")
    want = np.asarray(m.rhs.model_spec.get_model_matrix(new))
    assert want.shape == (9, len(m.rhs.columns))
    for spec in (r.rhs.model_spec, r.rhs.__wrapped__.model_spec, r.rhs.filter(r.rhs.column("x") > 0).model_spec):
        got = spec.get_model_matrix(new)
        assert isinstance(got, XtX.Design) and got.columns == m.rhs.columns
        np.testing.assert_array_equal(np.asarray(got), want)
    np.testing.assert_array_equal(np.asarray(r.model_spec.get_model_matrix(new).lhs)[:, 0], new.y)
    for spec in (m.rhs.model_spec, r.rhs.model_spec, m.model_spec, r.model_spec):
        with pytest.raises(NotImplementedError, match="cannot be applied to new data in DuckDB"):
            xtx(spec, src, **kw)


def test_remote_errors(remote):
    d, src, kw = remote
    for formula, more, error, message in (
            ("f ~ x", {}, NotImplementedError, "must be numeric"),
            ("y ~ x | z", {}, NotImplementedError, "several parts"),
            ("~ poly(x, 2)", {}, NotImplementedError, "no SQL translation"),
            ("~ x", {"na_action": "ignore"}, NotImplementedError, "na_action"),
            ("~ x", {"drop_rows": {1}}, NotImplementedError, "drop_rows"),
            ("~ x", {"output": "numpy"}, FormulaMaterializationError, "output")):
        with pytest.raises(error, match=message):
            if "drop_rows" in more:
                XtX.FormulaicMaterializer(src, **kw.get("materializer_params", {})).get_model_matrix(formula, **more)
            else:
                xtx(formula, src, **more, **kw)
    with pytest.raises(ValueError, match="`materializer_params` are for lazy frames"):
        xtx("x", d, materializer_params={"table": "d"})


def test_from_array():
    X = np.arange(6.0).reshape(3, 2, order="F")
    assert XtX.from_array(X).columns == ["x0", "x1"]
    assert XtX.from_array(pd.DataFrame(X, columns=["a", "b"])).columns == ["a", "b"]
    D = XtX.from_array(X, names=["u", "v"])
    np.testing.assert_array_equal(D[:, "v"] @ [1.0], X[:, 1])
    np.testing.assert_array_equal(np.asarray(XtX.from_array([[1, 2], [3, 4]])), [[1, 2], [3, 4]])
    for bad, error, message in ((lambda: XtX.from_array("~ x"), TypeError, "FormulaicMaterializer"),
                                (lambda: XtX.from_array(X[:, 0]), ValueError, "two dimensions"),
                                (lambda: XtX.from_array(X, names=["u"]), ValueError, "one name per column"),
                                (lambda: XtX.design_matrix(X), AttributeError, "XtX.from_array"),
                                (lambda: XtX.design_matrices("y ~ x", X), AttributeError, "FormulaicMaterializer")):
        with pytest.raises(error, match=message):
            bad()


def test_other_ways_to_ask():
    d = make()
    same(Formula("x + f").get_model_matrix(d, materializer=XtX.FormulaicMaterializer), model_matrix("x + f", d))
    assert type(model_matrix("x", d).__wrapped__) is pd.DataFrame  # the default is unchanged
    with pytest.raises(FormulaMaterializationError):
        xtx("x", d, output="numpy")
    with pytest.raises(AttributeError):
        XtX.nothing


def test_copies():
    def double(v):  # a local function, which the design finds again for new columns
        return 2 * v

    unused = (i for i in range(3))  # (cannot be pickled)
    m = model_matrix("x * f + double(z)", make(), materializer=XtX.FormulaicMaterializer)
    assert set(m._src[2]) == {"double"} and unused
    np.testing.assert_array_equal(m.column("double(x)"), 2 * make().x)
    m = xtx("x * f", make())
    for c in (copy.copy(m), copy.deepcopy(m), pickle.loads(pickle.dumps(m))):
        assert np.array_equal(np.asarray(c), np.asarray(m)) and c.model_spec.materializer == "XtX"


def test_formulaic_is_unchanged():
    """formulaic never chooses XtX's materializer: other packages get what they would without it."""
    cls = XtX.FormulaicMaterializer
    d = make()
    for data in (d, d.to_dict("list"), d.to_records(index=False), np.asarray(d), None):
        assert not cls.SUPPORTS_INPUT(data)
        for output in (None, "pandas", "numpy", "sparse", "XtX", "other"):
            try:
                chosen = FormulaMaterializer.for_data(data, output=output)
            except FormulaMaterializerNotFoundError:
                continue
            assert not issubclass(chosen, cls)
    assert not any(issubclass(c, cls) for cs in FormulaMaterializer.REGISTERED_INPUTS.values() for c in cs)
    assert [c for c in FormulaMaterializer.REGISTERED_NAMES.values() if issubclass(c, cls)] == [cls]


def test_import_is_lazy():
    code = ("import sys, XtX; assert 'formulaic' not in sys.modules; XtX.FormulaicMaterializer; "
            "assert 'formulaic' in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("version, ok", [
    ("1.2.1", True), ("1.2.2", True), ("1.10.0", True), ("1.3.0.dev1+gabc123", True),
    ("1.2.0", False), ("0.6.6", False), ("2.0.0", False), ("2.0.0rc1", False)])
def test_versions_of_formulaic(version, ok):
    from XtX._optional import check_formulaic
    if ok:
        return check_formulaic(version)
    with pytest.raises(ImportError, match=rf"version {version} is installed: pip install .formulaic>=1.2.1,<2"):
        check_formulaic(version)


def test_versions_of_formulaic_are_those_of_the_extras():
    from XtX._optional import FORMULAIC
    path = Path(__file__).parents[1] / "pyproject.toml"
    if not path.is_file():
        pytest.skip("no pyproject.toml next to the tests")
    low, high = (".".join(map(str, v)) for v in FORMULAIC)
    found = re.findall(r'"formulaic([^"]*)"', path.read_text())
    assert found and set(found) == {f">={low},<{high}"}


# ---- frames that narwhals knows ----

def _frame():
    rng = np.random.default_rng(3)
    n = 300
    d = pd.DataFrame({"y": rng.normal(size=n), "x": rng.normal(size=n), "f": rng.choice(list("abc"), n),
                      "w": rng.uniform(1, 2, n), "my col": rng.normal(size=n)})
    d.loc[:3, "x"] = np.nan
    d.loc[5, "f"] = None
    return d


def _sources(d):
    nw = pytest.importorskip("narwhals")
    pl = pytest.importorskip("polars")
    import narwhals.stable.v1 as v1

    p = pl.DataFrame({c: [None if pd.isna(v) else v for v in d[c]] for c in d})
    out = {"narwhals": nw.from_native(d), "stable": v1.from_native(p), "lazy": p.lazy()}
    out["narwhals lazy"] = nw.from_native(out["lazy"])
    return out


@pytest.mark.parametrize("source", ["narwhals", "stable", "lazy", "narwhals lazy", "dask"])
@pytest.mark.parametrize("formula", ["y ~ x * f", "y ~ `my col` + poly(w, 2)", "y ~ C(f, contr.sum) + np.log(w)",
                                     "y ~ .", "y ~ 1"])
def test_frames_of_narwhals(source, formula):
    d = _frame()
    if source == "dask":
        data = pytest.importorskip("dask.dataframe").from_pandas(d, npartitions=3)
    else:
        data = _sources(d)[source]
    m, r = (model_matrix(formula, x, materializer=XtX.FormulaicMaterializer) for x in (data, d))
    assert m.rhs.columns == r.rhs.columns and m.rhs.structured == r.rhs.structured
    np.testing.assert_array_equal(np.asarray(m.rhs), np.asarray(r.rhs))
    np.testing.assert_array_equal(np.asarray(m.lhs), np.asarray(r.lhs))
    for spec, new in ((m.rhs.model_spec, d[10:20]), (r.rhs.model_spec, data)):
        np.testing.assert_array_equal(np.asarray(spec.get_model_matrix(new)),
                                      np.asarray(r.rhs.model_spec.get_model_matrix(d[10:20] if new is not data else d)))


def test_columns_of_a_lazy_frame():
    lf = _sources(_frame())["lazy"]
    M = XtX.FormulaicMaterializer
    D = model_matrix("~ x", lf, materializer=M)
    with pytest.raises(ValueError, match="name 'w' is not defined"):
        D.column("w")
    for columns in ("w", ["w"]):
        D = model_matrix("~ x", lf, materializer=M, materializer_params={"columns": columns})
        np.testing.assert_array_equal(D.column("w"), _frame()["w"][4:])
    with pytest.raises(ValueError, match="no column 'nope'"):
        model_matrix("~ x", lf, materializer=M, materializer_params={"columns": ["nope"]})
    with pytest.raises(ValueError, match="'columns' and 'collect'"):
        model_matrix("~ x", lf, materializer=M, materializer_params={"table": "d"})


def test_lazy_frames_of_databases_are_collected_on_request():
    pytest.importorskip("duckdb")
    session = pytest.importorskip("sqlframe.duckdb").DuckDBSession()
    d = _frame()[["y", "x", "f"]].dropna()
    data = session.createDataFrame(d)
    M = XtX.FormulaicMaterializer
    with pytest.raises(ValueError, match='"collect": True'):
        model_matrix("y ~ x + f", data, materializer=M)
    m = model_matrix("y ~ x + f", data, materializer=M, materializer_params={"collect": True})
    r = model_matrix("y ~ x + f", d, materializer=M)
    np.testing.assert_allclose(m.rhs.T @ m.lhs, r.rhs.T @ r.lhs)


def test_duckdb_relations():
    duckdb = pytest.importorskip("duckdb")
    import narwhals as nw

    d = _frame()
    con = duckdb.connect()
    con.register("frame", d)
    con.execute("CREATE TABLE d AS SELECT * FROM frame")
    M = XtX.FormulaicMaterializer
    f = "y ~ x * f + np.log(w)"
    views = con.execute("SELECT view_name FROM duckdb_views()").fetchall()
    for data, ref in ((con.table("d"), d), (con.sql("SELECT * FROM d WHERE w > 1.5"), d[d.w > 1.5]),
                      (con.table("d").filter("x > 0"), d[d.x > 0]), (nw.from_native(con.table("d")), d)):
        m, r = model_matrix(f, data, materializer=M), model_matrix(f, ref, materializer=M)
        assert isinstance(m.rhs, XtX.RemoteDesign) and m.rhs.n == r.rhs.n and m.rhs.columns == r.rhs.columns
        np.testing.assert_allclose(m.rhs.T @ (m.rhs.column("w")[:, None] * m.rhs),
                                   r.rhs.T @ (r.rhs.column("w")[:, None] * r.rhs))
        np.testing.assert_allclose(m.rhs.T @ m.lhs, r.rhs.T @ r.lhs)
        b = np.arange(m.rhs.p) / 10
        np.testing.assert_allclose(((m.rhs @ b) * m.rhs.column("w")).sum(), np.sum((r.rhs @ b) * r.rhs.column("w")))
        g, h = XtX.design_statistic(m.rhs, "mean", by="f"), XtX.design_statistic(r.rhs, "mean", by=ref.dropna()["f"])
        np.testing.assert_allclose(g.values[np.argsort(g.index)], h.values[np.argsort(h.index)])
        pos = m.rhs.filter(m.rhs.column("w") > 1.7)
        assert pos.n == np.sum(r.rhs.column("w") > 1.7)
    assert con.execute("SELECT view_name FROM duckdb_views()").fetchall() == views  # nothing left in the database
    with pytest.raises(ValueError, match="only with a connection"):
        model_matrix(f, con.table("d"), materializer=M, materializer_params={"table": "d"})


def test_batches_of_a_duckdb_relation():
    duckdb = pytest.importorskip("duckdb")
    pytest.importorskip("pyarrow")
    d = _frame()
    con = duckdb.connect()
    con.register("d", d)
    m = model_matrix("y ~ x + f", con.table("d"), materializer=XtX.FormulaicMaterializer)
    got = XtX.design_reduce(m.rhs, lambda X, y: X.T @ y, "y")
    np.testing.assert_allclose(np.ravel(got), np.ravel(m.rhs.T @ m.lhs))


def test_dot_in_a_formula_of_a_database(tmp_path):
    duckdb = pytest.importorskip("duckdb")
    d = _frame()
    con = duckdb.connect()
    con.register("frame", d)
    con.execute('CREATE TABLE "a ""d""" AS SELECT * FROM frame')
    con.execute(f"COPY frame TO '{tmp_path / 'd.parquet'}' (FORMAT PARQUET)")
    M = XtX.FormulaicMaterializer
    ref = model_matrix("y ~ .", d, materializer=M).rhs
    for data, params in ((con, {"table": 'a "d"'}), (con.table("frame"), {}), (tmp_path / "d.parquet", {})):
        D = model_matrix("y ~ .", data, materializer=M, materializer_params=params).rhs
        assert D.columns == ref.columns
        np.testing.assert_allclose(D.crossprod(), ref.crossprod())


def test_column_reads_functions_on_polars_data():
    pl = pytest.importorskip("polars")
    D = model_matrix("~ x", pl.DataFrame({"x": [1.0, 2.0], "w": [3.0, 4.0]}), materializer=XtX.FormulaicMaterializer)
    np.testing.assert_array_equal(D.column("log(w) + np.sqrt(x)"), np.log([3.0, 4.0]) + np.sqrt([1.0, 2.0]))


@pytest.mark.parametrize("formula", ["x + z", "x * f + poly(z, 2)", "C(f, contr.sum) + x:g"])
def test_missing_rows_are_dropped_by_position(formula):
    # rows of two data sets under each other: labels repeat, and only one of the two rows of a label is dropped
    d = make(40)
    both = pd.concat([with_missing(d), d])
    m = xtx(formula, both)
    np.testing.assert_array_equal(np.asarray(m), np.asarray(xtx(formula, both.reset_index(drop=True))))
    assert list(m.index) == list(np.delete(both.index, [3, 9]))
    np.testing.assert_array_equal(m.column("z"), both["z"].to_numpy()[np.delete(np.arange(80), [3, 9])])


def test_a_factor_with_one_level_in_polars():
    pl = pytest.importorskip("polars")
    m = xtx("x + C(f)", pl.DataFrame({"x": [1.0, 2.0], "f": ["a", "a"]}))
    assert m.columns == ["Intercept", "x"]


def test_the_data_of_a_design_are_not_kept_twice():
    import gc
    import tracemalloc

    d = make(20000)
    xtx("y ~ np.log(z**2) + x", with_missing(d.head(20)))
    gc.collect()
    gc.disable()
    tracemalloc.start()
    try:
        m = xtx("y ~ np.log(z**2) + x", d)
        held = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()
        gc.enable()
    assert m.rhs.shape == (20000, 3)
    assert held < 1.5 * 3 * d["x"].nbytes  # (y, x and the logarithm; no positions of the rows, no evaluated factors)


def test_products_of_a_model_matrix_do_not_need_the_proxy():
    """The proxies of wrapt, from which formulaic makes its ModelMatrix, have no `@` before 2.0."""
    d = pd.DataFrame({"x": [1.0, 2.0, 4.0], "y": [3.0, 1.0, 2.0]})
    D, X = model_matrix("~ x", d, materializer=XtX.FormulaicMaterializer), np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 4.0]])
    assert {"__matmul__", "__rmatmul__"} <= vars(type(D)).keys()
    np.testing.assert_allclose(D @ np.array([1.0, 2.0]), X @ np.array([1.0, 2.0]))
    np.testing.assert_allclose(d["y"].to_numpy() @ D, d["y"].to_numpy() @ X)
