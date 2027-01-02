"""design_reduce(): sums over batches from a function, Arrow, DuckDB and Parquet, and groups of identical rows."""

import math

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix

import XtX


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(381)
    n = 780
    return pd.DataFrame({
        "fare": np.tile(np.arange(1.0, 14), 60), "g": pd.Categorical(np.tile(np.repeat(list("abc"), 5), 52)),
        "off": np.tile([0, 0.25], 390), "w": rng.uniform(size=n), "y": rng.integers(0, 2, n).astype(float),
        "id": np.arange(n)})


FORMULA = "~ fare * g"


def moments(X, y, w):
    return {"n": X.n, "xtx": X.crossprod(weights=w), "xty": X.T @ (w * y)}


def same(a, b):
    assert list(a) == list(b)
    for k in a:
        np.testing.assert_allclose(a[k], b[k], rtol=1e-10, atol=1e-9, err_msg=k)


def reader(data, size=100):
    return lambda i: data.iloc[size * i:size * (i + 1)]


@pytest.fixture(params=["memory", "function", "polars", "arrow table", "arrow dataset", "duckdb", "parquet"])
def source(request, data, tmp_path, monkeypatch):
    """The design in memory or in batches."""
    kind = request.param
    if kind == "memory":
        yield design_matrix(FORMULA, data)
        return
    if kind in ("function", "polars"):
        read = reader(data)
        if kind == "polars":
            pytest.importorskip("polars")
            from _frames import to_polars

            yield XtX.from_batches(design_matrix(FORMULA, data), lambda i: to_polars(read(i)), n_chunks=9)
        else:
            yield XtX.from_batches(design_matrix(FORMULA, data), read, n_chunks=9)
        return
    monkeypatch.setattr("XtX._reduce._BATCH_ROWS", 100)
    if kind.startswith("arrow"):
        pa = pytest.importorskip("pyarrow")
        table = pa.Table.from_pandas(data)
        if kind == "arrow dataset":
            import pyarrow.dataset
            import pyarrow.parquet

            pyarrow.parquet.write_table(table, tmp_path / "d.parquet")
            table = pyarrow.dataset.dataset(tmp_path / "d.parquet")
        yield XtX.from_batches(design_matrix(FORMULA, data[:20]), table)
        return
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect()
    con.register("df", data)
    con.execute("CREATE TABLE d AS SELECT * FROM df")
    if kind == "duckdb":
        yield design_matrix(FORMULA, con, table="d")
    else:
        con.execute(f"COPY d TO '{tmp_path / 'e.parquet'}' (FORMAT PARQUET)")
        yield design_matrix(FORMULA, str(tmp_path / "e.parquet"))
    con.close()


def _inputs(D, data, names):
    return [data[k].to_numpy() if isinstance(D, XtX.Design) else k for k in names]


def test_sums(source, data):
    D = design_matrix(FORMULA, data)
    assert source.columns == D.columns and source.p == D.p
    want = moments(D, data["y"].to_numpy(), data["w"].to_numpy())
    y, w = _inputs(source, data, ["y", "w"])
    same(XtX.design_reduce(source, moments, y, w), want)
    same(XtX.design_reduce(source, moments, w=w, y=y), want)
    # numbers, arrays, and inputs that are None
    assert XtX.design_reduce(source, lambda X, v: X.n if v is None else -1, None) == 780.0
    np.testing.assert_allclose(XtX.design_reduce(source, lambda X: X.sum()), D.sum())


def test_rows_of_batches(source, data):
    # the design and the inputs of a batch are the same rows
    def rows(X, i):
        assert isinstance(X, XtX.Design) and X.n == len(i)
        return [(int(k), x) for k, x in zip(i, np.asarray(X))]

    i, = _inputs(source, data, ["id"])
    out = sorted(XtX.design_reduce(source, rows, i, merge=lambda a, b: a + b), key=lambda r: r[0])
    np.testing.assert_array_equal([k for k, _ in out], data["id"])
    np.testing.assert_array_equal(np.array([x for _, x in out]), np.asarray(design_matrix(FORMULA, data)))


def test_loss_over_batches(source, data):
    D, b = design_matrix(FORMULA, data), np.linspace(-0.1, 0.1, 6)
    y, w = _inputs(source, data, ["y", "w"])
    def step(X, y, w):
        from scipy.special import expit

        y, w = np.asarray(y), np.asarray(w)
        eta = X @ b
        mu = expit(eta)
        return dict(value=(w * (np.log1p(np.exp(eta)) - y * eta)).sum(),
                    gradient=X.T @ (w * (mu - y)),
                    hessian=X.crossprod(weights=w * mu * (1 - mu)))

    same(XtX.design_reduce(source, step, y, w), step(D, data["y"], data["w"]))


def _stats(y, w, off):
    return {"w": w, "wy": w * y, "wyy": w * y * y}


def _score(x, w, wy, off):
    m = 1 / (1 + np.exp(-(x @ np.linspace(-0.1, 0.1, x.p) + off)))
    return {"g": x.T @ (w * m - wy), "H": x.crossprod(weights=w * m * (1 - m))}


def test_compress(source, data):
    D, y, w, off = design_matrix(FORMULA, data), *(data[k].to_numpy() for k in ("y", "w", "off"))
    inputs = dict(zip(("y", "w", "off"), _inputs(source, data, ["y", "w", "off"])))

    def first(X, y, w, off):
        return moments(X, y, w)

    a = XtX.design_reduce(source, first, **inputs, compress={"by": "off", "statistics": _stats})
    assert a["compressed"] and a["reason"] is None and a["rows"] == 780
    same(a["result"], moments(D, y, w))
    assert a["x"].n == len(data[["fare", "g", "off"]].drop_duplicates()) == len(a["counts"])
    assert a["x"].columns == D.columns and a["x"].structured
    assert a["counts"].sum() == 780 and list(a["sums"]) == ["w", "wy", "wyy"] and list(a["keys"]) == ["off"]
    np.testing.assert_allclose(a["x"].crossprod(weights=a["sums"]["w"]), D.crossprod(weights=w))
    np.testing.assert_allclose(a["sums"]["wyy"].sum(), (w * y * y).sum())
    # the derivatives of a logit at a point, with weights and offsets
    same(_score(a["x"], a["sums"]["w"], a["sums"]["wy"], a["keys"]["off"]), _score(D, w, w * y, off))
    b = XtX.design_reduce(source, compress=True)
    assert b["result"] is None and b["sums"] == b["keys"] == {}
    np.testing.assert_array_equal(b["counts"], np.full(39, 20.0))


def test_compress_batches_preserves_shared_encodings_and_numeric_order():
    x = np.array([1., 2., 1., 2., 2., 2., 1., 2.])
    d = pd.DataFrame(dict(g=pd.Categorical(list("aaaabbaa"), categories=list("abc")),
                          h=list("uuuuvvuu"), x=x, z=3 - x), copy=False)
    D = design_matrix("0 + g + h + g:h + x + z", d)
    expected = np.asarray(D)[[0, 1, 4]]
    batches = XtX.from_batches(D, reader(d, 4), n_chunks=2)
    out = XtX.design_reduce(batches, compress=True)
    x[:] = 0.
    assert out["x"]._owns_storage()
    np.testing.assert_array_equal(np.asarray(out["x"]), expected)
    np.testing.assert_array_equal(out["counts"], [3, 3, 2])


@pytest.mark.parametrize("seed", range(4))
def test_compress_keeps_small_terms(seed):
    """The sums survive large terms that cancel, in any order, within a batch and between batches."""
    rng = np.random.default_rng(seed)
    far = rng.normal(size=400) * 2.0**60
    d = pd.DataFrame({"k": np.tile(np.arange(4.0), 300), "y": np.concatenate([far, rng.normal(size=400), -far])})
    if seed:
        d = d.iloc[rng.permutation(1200)].reset_index(drop=True)
    want = [math.fsum(d["y"][d["k"] == k]) for k in d["k"].unique()]
    D = design_matrix("~ k", d)
    batches = XtX.from_batches(design_matrix("~ k", d[:7]), lambda i: d[7 * i:7 * i + 7], n_chunks=172)
    for z in (XtX.design_reduce(D, y=d["y"], compress=True), XtX.design_reduce(batches, y="y", compress=True)):
        assert z["counts"].tolist() == [300] * 4
        np.testing.assert_allclose(z["sums"]["y"], want, rtol=0, atol=1e-9)  # (the terms: 2^60)


def test_compress_sums_beside_moments_and_overflow():
    ones, big = np.ones((4, 1)), np.finfo(float).max
    assert XtX.design_reduce(ones, y=[2.0**60, 1, 0, -(2.0**60)], compress=True)["sums"]["y"] == 1
    assert XtX.design_reduce(ones, y=[big, 1, 0, -big], compress=True)["sums"]["y"] == 1
    z = XtX.design_reduce(ones, y=[2.0**60, 1, 3, -(2.0**60)], w=np.ones(4), compress={"moments": ["y", "w"]})
    assert z["sums"]["y"] == 4 and z["sums"]["w"] == 4


def test_compress_gives_up_without_a_second_pass(data):
    read, calls = reader(data, 13), {"read": 0, "stats": 0}

    def count(i):
        calls["read"] += 1
        return data[:0] if i == 1 else read(i - (i > 1))

    def stats(y, w):
        calls["stats"] += 1
        return {"w": w}

    D = design_matrix(FORMULA, data)
    s = XtX.from_batches(design_matrix(FORMULA, data), count, n_chunks=61)
    want = moments(D, data["y"].to_numpy(), data["w"].to_numpy())
    old = XtX.options(remote_compress_max=13)
    try:
        z = XtX.design_reduce(s, moments, y="y", w="w", compress={"statistics": stats})
    finally:
        XtX.options(**old)
    assert not z["compressed"] and z["reason"] == "limit exceeded" and "x" not in z
    assert calls == {"read": 61, "stats": 2}
    same(z["result"], want)
    z = XtX.design_reduce(s, moments, y="y", w="w", compress={"max_bytes": 1})
    assert z["reason"] == "limit exceeded"
    same(z["result"], want)


def test_reasons_and_keys():
    reduce = XtX.design_reduce
    assert reduce(np.arange(15.0).reshape(5, 3), compress=True)["reason"] in ("limit exceeded", "insufficient repetition")
    z = reduce(np.array([[1.0], [1], [2], [2]]), y=[1, 2, 3, 4], compress=True)
    np.testing.assert_array_equal(z["sums"]["y"], [3, 7])
    np.testing.assert_array_equal(np.asarray(z["x"]), [[1], [2]])
    np.testing.assert_array_equal(reduce(np.array([[0.0], [-0.0], [0.0], [-0.0]]), compress=True)["counts"], [2, 2])
    big = np.finfo(float).max
    assert reduce(np.ones((4, 1)), y=np.full(4, big), compress=True)["reason"] == "non-finite sum"
    d = pd.DataFrame({"x": [1.0, 1, 2, 2], "f": list("aabb")})
    D = design_matrix("~ x + f", d)
    for x in (D - 2 * D, D[:, [0, 1]], 2 * D):
        assert reduce(x, compress=True)["reason"] == "unsupported layout"
    assert reduce(design_matrix("~ 1", d), compress=True)["counts"].tolist() == [4]
    # a term that formulaic builds densely
    z = reduce(design_matrix("~ x:2", d), compress=True)
    assert z["compressed"] and z["counts"].tolist() == [2, 2]


@pytest.mark.parametrize("payload", [np.array([1, 7, 1]), np.array([1, "hidden", 1], dtype=object)])
def test_local_batch_preserves_mask_for_keys_and_sums(payload):
    X = np.ones((3, 1))
    y = np.ma.array(payload, mask=[False, True, False])
    assert XtX.design_reduce(X, lambda D, v: np.ma.count_masked(v), y) == 1
    for compress in (True, {"by": "y"}):
        with pytest.raises(ValueError, match="`y` must be finite"):
            XtX.design_reduce(X, y=y, compress=compress)


def test_moments_of_groups():
    A = np.tile([1.0, 2.0], 3)[:, None]
    z = XtX.design_reduce(A, y=1e12 + np.array([1, 1, 2, 2, 3, 3]), w=np.tile([2.0, 0.0], 3),
                          compress={"moments": ["y", "w"]})
    np.testing.assert_array_equal(z["moments"]["mean"], [1e12 + 2, 0])
    np.testing.assert_array_equal(z["moments"]["ss"], [4, 0])
    with pytest.raises(ValueError, match="non-negative"):
        XtX.design_reduce(A, y=np.arange(6), w=-np.arange(6), compress={"moments": ["y", "w"]})


def test_merge(data):
    parts = [data[:0], data[:3], data[:0], data[3:8], data[8:12]]
    s = XtX.from_batches(design_matrix("~ g", data), parts.__getitem__, n_chunks=5)
    assert XtX.design_reduce(s, lambda X: str(X.n), merge=lambda a, b: a + b) == "354"
    assert XtX.design_reduce(s, lambda X: None, merge=lambda a, b: 1 if a is None else a + 1) == 2
    assert XtX.design_reduce(design_matrix("~ g", data), lambda X: None, merge=max) is None
    z = XtX.design_reduce(s, lambda X, y: (y.min(), y.max()), y="id", compress=True,
                          merge=lambda a, b: (min(a[0], b[0]), max(a[1], b[1])))
    assert z["result"] == (0, 11) and z["compressed"]


def test_missing_values_and_state(data):
    # batches keep the rows with missing values, and the levels and the state of the prototype
    d = data.assign(fare=data.fare.where(data.id != 5))
    s = XtX.from_batches(design_matrix("~ poly(fare, 2) + g", data), reader(d), n_chunks=8)
    X = np.concatenate(XtX.design_reduce(s, lambda X: [np.asarray(X)], merge=lambda a, b: a + b))
    full = np.asarray(design_matrix("~ poly(fare, 2) + g", data))
    assert np.isnan(X[5, 1:3]).all()
    keep = np.arange(780) != 5
    np.testing.assert_allclose(X[keep], full[keep])


def test_remote_inputs(data):
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect()
    con.register("d", data)
    R, D = design_matrix(FORMULA, con, table="d"), design_matrix(FORMULA, data)
    y, w, b = data["y"].to_numpy(), data["w"].to_numpy(), np.ones(D.p)
    assert R.p == D.p  # resolve the factor levels before measuring batch queries
    n = len(R._log)
    z = XtX.design_reduce(R, lambda X, r, Y, g: {"xtr": X.T @ r, "xty": X.T @ Y, "a": np.sum(g == "a")},
                          R.column("y") - R @ b, ["y", "w * 2"], "g")
    assert len(R._log) == n + 1  # one query
    np.testing.assert_allclose(z["xtr"], D.T @ (y - D @ b))
    np.testing.assert_allclose(z["xty"], D.T @ np.column_stack([y, 2 * w]))
    assert z["a"] == np.sum(data["g"] == "a")
    # rows that are scaled or filtered
    S, F = R.column("w") * R, R.filter(R.column("fare") > 6)
    np.testing.assert_allclose(XtX.design_reduce(S, lambda X, y: X.T @ y, "y"), D.T @ (w * y))
    keep = data["fare"].to_numpy() > 6
    np.testing.assert_allclose(XtX.design_reduce(F, lambda X, y: X.T @ y, "y"), D[keep].T @ y[keep])
    assert XtX.design_reduce(design_matrix("~ 1", con, table="d"), lambda X: X.n) == 780
    with pytest.raises(ValueError, match="another remote design"):
        XtX.design_reduce(R, lambda X, y: 0, design_matrix("~ 1", con, table="d").column("y"))
    by_g = XtX.design_reduce(design_matrix("~ g", con, table="d"), compress=True)
    assert sorted(by_g["counts"]) == sorted(data["g"].value_counts())


def test_errors(data):
    D, f = design_matrix(FORMULA, data), reader(data)
    s = XtX.from_batches(design_matrix(FORMULA, data), f, n_chunks=8)
    y = data["y"].to_numpy()
    for call, error, message in (
            (lambda: XtX.from_batches("~ g", f, n_chunks=8), TypeError, "made from a formula"),
            (lambda: XtX.from_batches(XtX.from_array(np.ones((2, 1))), f, n_chunks=8), TypeError, "made from a formula"),
            (lambda: XtX.from_batches(design_matrix("~ g", data), f), ValueError, "n_chunks"),
            (lambda: XtX.from_batches(design_matrix("~ g", data), f, n_chunks=0), ValueError, "n_chunks"),
            (lambda: XtX.from_batches(design_matrix("~ g", data), data), TypeError, "Batches come from"),
            (lambda: XtX.design_reduce(D), ValueError, "FUN"),
            (lambda: XtX.design_reduce(D, compress={"unknown": 1}), ValueError, "compress"),
            (lambda: XtX.design_reduce(D, moments, y, y, compress=True), TypeError, "keyword"),
            (lambda: XtX.design_reduce(D, compress=True, merge=max), ValueError, "needs `FUN`"),
            (lambda: XtX.design_reduce(D, y=y, compress={"by": "oops"}), ValueError, "`by`"),
            (lambda: XtX.design_reduce(D, compress={"max_bytes": -1}), ValueError, "max_bytes"),
            (lambda: XtX.design_reduce(D, y=y, compress={"statistics": lambda y: {"a": 1}}), ValueError, "length 780"),
            (lambda: XtX.design_reduce(D, lambda X, y: 0, y[:2]), ValueError, "one value or row"),
            (lambda: XtX.design_reduce(D, lambda X: "a"), TypeError, "must return numbers"),
            (lambda: XtX.design_reduce(D, lambda X: {}), TypeError, "must return numbers"),
            (lambda: XtX.design_reduce(s, lambda X, y: 0, "missing"), ValueError, "missing"),
            (lambda: XtX.design_reduce(s, lambda X, y: 0, y), TypeError, "names of columns"),
            (lambda: XtX.design_reduce(s, lambda X, i: np.ones(i[0] % 7 + 1), "id"), ValueError, "same names and shapes"),
            (lambda: XtX.design_reduce(D[:0], lambda X: 0), ValueError, "no rows"),
            (lambda: np.asarray(s), TypeError, "design_reduce")):
        with pytest.raises(error, match=message):
            call()
    with pytest.raises(ZeroDivisionError):
        XtX.design_reduce(s, lambda X: 1 / 0)
