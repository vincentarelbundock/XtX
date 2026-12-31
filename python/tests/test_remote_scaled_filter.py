"""Remote designs with scaled rows (s * D) and predicate filters (D.filter(...)) (xtx#8hpj), against the in-memory
design of the same rows."""

import numpy as np
import pandas as pd
import pytest

import XtX
from _frames import design_matrix, moments
from XtX import quadratic_diagonal
from test_remote import _frame, _load, _same

duckdb = pytest.importorskip("duckdb")
from XtX._remote_columns import RemoteColumn  # noqa: E402
from XtX._remote_scaled import RemoteScaled  # noqa: E402


@pytest.fixture
def con():
    c = duckdb.connect()
    yield c
    c.close()


def _setup(con, formula="y ~ f * x + h", na=False, **kw):
    d = _frame(na=na)
    d["id"] = np.arange(len(d))
    df = _load(con, d)
    D = design_matrix(formula, con, table="d", **kw)
    E = design_matrix(formula, df)
    return df.loc[E.index], D, E


def _close(a, b):
    np.testing.assert_allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=1e-9, atol=1e-11)


def _by_id(col, r):
    return col.to_frame(keep="id").set_index("id").loc[r["id"]].iloc[:, 0].to_numpy()


@pytest.mark.parametrize("which", ["number", "negative", "zero", "column", "product", "boolean", "divide"])
def test_scaled_products(con, which):
    r, D, E = _setup(con)
    b = np.linspace(-1, 1, D.p)
    s, sv = {
        "number": (2.5, np.full(D.n, 2.5)),
        "negative": (-0.5, np.full(D.n, -0.5)),
        "zero": (0.0, np.zeros(D.n)),
        "column": (D.column("z") - 1.0, r.z.to_numpy() - 1.0),  # negative, zero-crossing scales
        "product": (np.exp(D @ b / 4), np.exp(E @ b / 4)),
        "boolean": (D.column("x") > 0, (r.x.to_numpy() > 0).astype(float)),
        "divide": (None, 1.0 / r.w.to_numpy()),
    }[which]
    n = len(D._log)
    S = D / D.column("w") if which == "divide" else s * D
    assert isinstance(S, RemoteScaled) and S.shape == D.shape and len(D._log) == n  # nothing read
    if which != "divide":
        assert isinstance(D * s, RemoteScaled)
    Es = sv * E
    w = r.w.to_numpy()
    y = r.y.to_numpy()
    # Gram: squared scales; transposed product: the scale once; independent weights on top
    _close(S.crossprod(), Es.crossprod())
    _close(S.T @ (S.column("w")[:, None] * S), Es.T @ (w[:, None] * Es))
    _close(S.T @ ((D.column("w") ** 2)[:, None] * S), Es.T @ ((w**2)[:, None] * Es))
    _close(S.T @ "y", Es.T @ y)
    _close(S.T @ ["y", "x"], Es.T @ r[["y", "x"]].to_numpy())
    _close(S.T @ (D.column("y") - D @ b), Es.T @ (y - E @ b))
    _close(S.sum(), Es.sum())
    _close(S.sum(weights="w"), Es.sum(weights=w))
    _close(S.mean(), Es.mean())
    _close(S.mean(weights=D.column("w")), Es.mean(weights=w))
    _close(XtX.design_statistic(S, "mean", weights="w"), XtX.design_statistic(Es, "mean", weights=w))
    # row-wise: predictions, row sums, quadratic forms are lazy columns
    n = len(D._log)
    cols = [S @ b, S.sum(axis=1), S.mean(axis=1), quadratic_diagonal(S, np.eye(D.p) + 0.1)]
    assert all(isinstance(c, RemoteColumn) for c in cols) and len(D._log) == n
    _close(_by_id(cols[0], r), Es @ b)
    _close(_by_id(cols[1], r), Es.sum(axis=1))
    _close(_by_id(cols[2], r), Es.mean(axis=1))
    _close(_by_id(cols[3], r), quadratic_diagonal(Es, np.eye(D.p) + 0.1))
    assert cols[0].to_frame().columns[0] == ".fitted"
    # scales multiply
    S2 = -(2 * S / D.column("w"))
    Es2 = -(2 * Es / w)
    _close(S2.crossprod(), Es2.crossprod())
    _close(S2.T @ "y", Es2.T @ y)


def test_missing_scales(con):
    r, D, E = _setup(con, na=True, formula="y ~ f + x")
    x = r.x.to_numpy()
    sv = np.where(x > 1, np.nan, r.z.to_numpy())
    Es = sv * E
    b = np.ones(D.p)
    # a NULL scale (SQL text) and a NaN one
    for s in (D.column("CASE WHEN x > 1 THEN NULL ELSE z END"), XtX.where(D.column("x") > 1, float("nan"), D.column("z"))):
        S = s * D
        with np.errstate(invalid="ignore"):
            for got, want in ((S.crossprod(), Es.crossprod()), (S.T @ "y", Es.T @ r.y.to_numpy()), (S.sum(), Es.sum())):
                assert np.all(np.isnan(got)) and np.all(np.isnan(want))
            _close(_by_id(S @ b, r), Es @ b)
    assert np.all(np.isnan((float("nan") * D).crossprod()))


def test_scale_errors(con):
    r, D, E = _setup(con, formula="y ~ f + x")
    D2 = design_matrix("y ~ f + x", con, table="d")
    _close((D * D).sum(axis=0), np.sum(np.asarray(E)**2, axis=0))
    for bad in (lambda: np.ones(D.n) * D, lambda: D * np.ones(D.n), lambda: D * [1.0] * D.n,
                lambda: D / pd.Series(np.ones(D.n)), lambda: D * "w", lambda: D.column("x") / D):
        with pytest.raises(TypeError):
            bad()
    with pytest.raises(ValueError, match="same design"):
        D2.column("w") * D
    with pytest.raises(ValueError, match="one column"):
        (D @ np.ones((D.p, 2))) * D
    S = D.column("w") * D
    with pytest.raises(ValueError, match="same design"):
        S.T @ (D2.column("w")[:, None] * S)
    with pytest.raises(ValueError, match="another remote design"):
        S.T @ D2.column("y")
    with pytest.raises(NotImplementedError):
        S.filter(D.column("x") > 0)
    with pytest.raises(TypeError, match="For a remote design `by` is a column of the table"):
        XtX.design_statistic(S, "sum", by=r.g.to_numpy())
    with pytest.raises(ValueError, match="another remote design"):
        XtX.design_groups(D2, "g").T @ S
    assert isinstance(S.column("y"), RemoteColumn) and S.column("y")._design is D.__wrapped__


@pytest.mark.parametrize("na", [False, True])
def test_statistics_by_group_of_scaled_rows(con, na):
    r, D, E = _setup(con, na=na)
    con.execute("UPDATE d SET w = NULL WHERE id = ?", [int(r.id.iloc[3])])  # (a missing weight or scale: its group)
    b, wv = np.linspace(-1, 1, D.p), r.w.where(r.id != r.id.iloc[3]).to_numpy()
    g, lazy, h = XtX.design_groups(D, "g"), XtX.design_groups(D, "g", lazy=True), XtX.design_groups(E, "g")
    e, ev = D.column("y") - D @ b, r.y.to_numpy() - E @ b
    for s, sv in ((e, ev), (D.column("w"), wv), (-2.0, np.full(D.n, -2.0))):
        for stat in ("sum", "mean", "max", "sd"):
            want = XtX.design_statistic(sv * E, stat, by="g")
            for by in ("g", g, lazy):
                got = XtX.design_statistic(s * D, stat, by=by)
                assert got.columns == want.columns and list(got.index) == list(want.index)
                _close(got.to_numpy(), want.values)
        for weights, v in (("w", wv), (D.column("x") > 0, (r.x > 0).to_numpy(float))):
            for stat in ("sum", "mean"):
                want = XtX.design_statistic(sv * E, stat, by="g", weights=v).values
                for by in ("g", g, lazy):
                    _close(XtX.design_statistic(s * D, stat, by=by, weights=weights).to_numpy(), want)
        for stat, w, v in (("sum", None, None), ("mean", None, None), ("sum", "k", r.k), ("mean", "k", r.k)):
            _close(XtX.design_statistic(s * D, stat, weights=w), XtX.design_statistic(sv * E, stat, weights=v))
        _close(g.T @ (s * D), h.T @ (sv * E))
        _close(np.asarray(lazy.T @ (s * D)), h.T @ (sv * E))
        with XtX.design_fuse() as z:
            z.output(a=g.T @ (s * D), b=XtX.design_statistic(s * D, "sum", by="g").values, c=(s * D).crossprod())
        _close(z["a"], h.T @ (sv * E))
        _close(z["b"], h.T @ (sv * E))


def test_groups_of_scaled_rows_have_the_missing_values_of_memory(con):
    # a missing scale, a missing weight, weights that sum to zero, a group of one row, and a level without rows
    d = pd.DataFrame({
        "g": pd.Categorical(list("aabbccddde"), list("edcbaz")), "f": list("uvuvuvuvuv"),
        "x": np.arange(10) - 3, "s": [2, 1, np.nan, 3, 1, 5, 1, -2, 3, 7], "w": [1, np.nan, 1, 2, -2, 2, 1, 0, 4, 3],
        "k": [3, -1, 4, 1, -5, 9, 2, 6, -5, 3], "m": [1, 2, 0, 0, 1, -1, 3, 0, 2, 10**12]})
    con.register("frame", d)
    con.execute("CREATE TYPE level AS ENUM ('e', 'd', 'c', 'b', 'a', 'z')")
    con.execute("CREATE TABLE d AS SELECT * REPLACE (g::VARCHAR::level AS g) FROM frame")
    D, E = design_matrix("~ x * f", con, table="d"), design_matrix("~ x * f", d)
    assert D.column("k").sum() == d.k.sum()  # (k and m are integers in the table)
    g, h = XtX.design_groups(D, "g"), XtX.design_groups(E, "g")
    g.levels
    kinds = set()
    for s in ("s", "k"):
        S, Es = D.column(s) * D, d[s].to_numpy() * E
        for stat in ("sum", "mean"):
            for w in (None, "w", "m"):
                for by, b in (("g", "g"), (g, h)):
                    n = len(D._log)
                    got = XtX.design_statistic(S, stat, by=by, weights=w)
                    assert len(D._log) == n + 1
                    want = XtX.design_statistic(Es, stat, by=b, weights=None if w is None else d[w])
                    assert list(got.index) == list(want.index) and len(want) == 5
                    np.testing.assert_allclose(got.values, want.values, rtol=1e-12)
                    kinds |= {str(v) for v in want.values.ravel() if not np.isfinite(v)}
    assert kinds == {"nan", "inf", "-inf"}


def test_scaled_sums_by_group_avoid_intermediate_overflow(con):
    # s * w overflows in the first group and underflows in the second, and s * x does not
    con.execute("CREATE TABLE d AS SELECT * FROM (VALUES (1e-200, 1e200, 1e200, 'a'), (1e200, 1e-200, 1e-200, 'b')) "
                "AS v(x, s, w, g)")
    D = design_matrix("~ 0 + x", con, table="d")
    E = design_matrix("~ 0 + x", con.table("d").df())
    for stat, want in (("sum", [[1e200], [1e-200]]), ("mean", [[1.0], [1.0]])):
        for by in ("g", XtX.design_groups(D, "g")):
            got = XtX.design_statistic(D.column("s") * D, stat, by=by, weights="w").values
            np.testing.assert_allclose(got, want, rtol=1e-12)
        got = XtX.design_statistic(np.array([1e200, 1e-200]) * E, stat, by="g", weights=[1e200, 1e-200]).values
        np.testing.assert_allclose(got, want, rtol=1e-12)


def test_filter_matches_memory(con):
    r, D, E = _setup(con, na=True)
    b = np.linspace(-1, 1, D.p)
    pred = (D.column("z") > 1) & (D @ b < 0.5)
    n = len(D._log)
    F = D.filter(pred)
    assert len(D._log) == n  # filtering is lazy
    keep = (r.z.to_numpy() > 1) & (E @ b < 0.5)
    G = E[np.flatnonzero(keep)]
    rk = r[keep]
    assert F.n == keep.sum() and F.columns == D.columns and F.p == D.p
    assert len(D._log) == n + 1  # one count on first use
    _close(F.T @ (F.column("w")[:, None] * F), G.T @ (rk.w.to_numpy()[:, None] * G))
    _close(F.T @ "y", G.T @ rk.y.to_numpy())
    _close(F.sum(), G.sum())
    _close(F.mean(weights="w"), G.mean(weights=rk.w.to_numpy()))
    _close(_by_id(F @ b, rk), G @ b)
    _close(F.column("y").sum(), rk.y.sum())
    _close(moments(F, "y")["yty"], moments(G, rk.y.to_numpy())["yty"])
    # filtered again, scaled
    F2 = F.filter(F.column("x") > 0)
    k2 = rk.x.to_numpy() > 0
    assert F2.n == k2.sum()
    _close(F2.crossprod(), G[np.flatnonzero(k2)].crossprod())
    S = F.column("w") * F
    _close(S.crossprod(), (rk.w.to_numpy() * G).crossprod())
    # another design: columns of D do not carry over
    with pytest.raises(ValueError, match="same design"):
        F.T @ (D.column("w")[:, None] * F)
    with pytest.raises(ValueError, match="different remote designs"):
        F.column("y") - D @ b
    with pytest.raises(TypeError, match="Boolean"):
        D.filter(D.column("x"))
    with pytest.raises(TypeError, match="Boolean"):
        D.filter(np.ones(D.n, dtype=bool))
    with pytest.raises(ValueError, match="another remote design"):
        D.filter(F.column("x") > 0)


def test_filter_keeps_levels(con):
    """A filter that leaves a level without rows keeps its columns (zeros)."""
    r, D, E = _setup(con, formula="y ~ C(k) * x + f")
    F = D.filter(D.column("k") < 4)
    keep = r.k.to_numpy() < 4
    G = E[np.flatnonzero(keep)]
    assert F.columns == D.columns
    j = D.columns.index("C(k)[T.4]")
    A = F.crossprod()
    assert A[j, j] == 0
    _close(A, G.crossprod())
    _close(F.T @ "y", G.T @ r.y.to_numpy()[keep])


def test_filter_to_no_rows(con):
    r, D, E = _setup(con, formula="y ~ f + x")
    Z = D.filter(D.column("x") > 1e9)
    assert Z.n == 0
    assert np.all(Z.crossprod() == 0) and np.all(Z.T @ "y" == 0) and np.all(Z.sum() == 0)
    y = Z.column("y")
    assert y.sum() == 0 and (y > 0).sum() == 0
    with pytest.warns(RuntimeWarning, match="empty"):
        assert np.isnan(y.mean())
    with pytest.raises(ValueError, match="zero-size"):
        y.min()
    with pytest.raises(ValueError, match="zero-size"):
        np.max(y)
    assert y.to_numpy().shape == (0,)


def test_scaled_weights_conditions_and_extreme_scales(con):
    """Roborev 1318: a SQL condition or a BOOLEAN column as weights of a scaled design (cast to DOUBLE); the quadratic
    diagonal scales the products before squaring them."""
    r, D, E = _setup(con, formula="y ~ f + x")
    S = D.column("w") * D
    Es = r.w.to_numpy() * E
    _close(S.T @ (S.column("x > 0")[:, None] * S), Es.T @ ((r.x.to_numpy() > 0).astype(float)[:, None] * Es))
    _close(S.T @ (S.column("lg")[:, None] * S), Es.T @ (r.lg.to_numpy().astype(float)[:, None] * Es))
    _close(S.sum(weights="x > 0"), Es.sum(weights=(r.x.to_numpy() > 0).astype(float)))
    _close(S.mean(weights="lg"), Es.mean(weights=r.lg.to_numpy().astype(float)))
    d = pd.DataFrame({"id": [0, 1, 2], "y": [1.0, 2.0, 3.0], "x": [1e-160, 2e-160, 1e-160]})
    _load(con, d, name="tiny")
    T = design_matrix("y ~ 0 + x", con, table="tiny")
    Et = 1e160 * design_matrix("y ~ 0 + x", d)
    q = quadratic_diagonal(1e160 * T, np.eye(1))
    _close(_by_id(q, d), quadratic_diagonal(Et, np.eye(1)))
    _close((1e160 * T).T @ "y", Et.T @ d.y.to_numpy())
    # a missing scale stays missing with V = 0
    Z = quadratic_diagonal(float("nan") * T, np.zeros((1, 1)))
    assert np.all(np.isnan(Z.to_numpy()))


def test_scaled_by_and_weighted_by_sql_predicates(con):
    """Roborev 1319: a column of SQL text that is BOOLEAN (D.column("x > 0")) as a scale and as weights."""
    r, D, E = _setup(con, formula="y ~ f + x")
    p = D.column("x > 0")
    pv = (r.x.to_numpy() > 0).astype(float)
    w = r.w.to_numpy()
    b = np.linspace(-1, 1, D.p)
    V = np.eye(D.p) + 0.1
    for S, Es in ((p * D, pv * E), (D.column("w") * D, w * E), ((p * D) / D.column("w"), pv / w * E)):
        for wt, wv in ((None, None), (p, pv), ("x > 0", pv)):
            scale = D.column(wt) if isinstance(wt, str) else wt
            _close(S.crossprod() if scale is None else S.T @ (scale[:, None] * S),
                   Es.crossprod() if wv is None else Es.T @ (wv[:, None] * Es))
            _close(S.sum(weights=wt), Es.sum(weights=wv))
            _close(S.mean(weights=wt), Es.mean(weights=wv))
        _close(S.T @ "y", Es.T @ r.y.to_numpy())
        _close(_by_id(quadratic_diagonal(S, V), r), quadratic_diagonal(Es, V))
        _close(_by_id(S @ b, r), Es @ b)


def test_weighted_means_use_the_projected_weight(con):
    con.execute("CREATE TABLE d AS SELECT 2.0 AS x, 3.0 AS s")
    con.execute("CREATE SEQUENCE seq START 1")
    for formula, expected in [("~ x", [1, 2]), ("~ 0 + x", [2])]:
        D = design_matrix(formula, con, table="d")
        for design, scale in [(D, 1), (D.column("s") * D, 3)]:
            start = len(D._log)
            np.testing.assert_allclose(design.mean(weights="nextval('seq')"), np.array(expected) * scale)
            assert len(D._log) == start + 1


def test_scaled_sums_avoid_intermediate_overflow(con):
    con.execute("CREATE TABLE d AS SELECT 1e-200 AS x, 1e200 AS s, 1e200 AS w")
    D = design_matrix("~ 0 + x", con, table="d")
    scaled = D.column("s") * D
    np.testing.assert_allclose(scaled.sum(weights="w"), [1e200])
    np.testing.assert_allclose(scaled.mean(weights="w"), [1])
