"""Regression helpers and explicit lazy group lookups."""

import numpy as np
import pytest

import XtX


def _fit(D, y):
    a = D.T @ D
    beta = np.linalg.solve(a, D.T @ y)
    e = y - D @ beta
    v = np.linalg.inv(a) @ D.crossprod(weights=e ** 2) @ np.linalg.inv(a)
    return beta, v, (e ** 2).sum()


def _within(x, g):
    means = (g.T @ x) / g.counts[:, None]
    z = x - g @ means
    return z.T @ z


def test_local():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(300, 4))
    y = rng.normal(size=300)
    d = XtX.from_array(x)
    beta, v, rss = _fit(d, y)
    pinv = np.linalg.pinv(x)
    expected = pinv @ y
    residual = y - x @ expected
    np.testing.assert_allclose(beta, expected)
    np.testing.assert_allclose(v, (pinv * residual**2) @ pinv.T)
    np.testing.assert_allclose(rss, residual @ residual)
    assert isinstance(beta, np.ndarray)


def test_large_shift_within():
    x = np.random.default_rng(7).normal(size=(70000, 4)) + 1e8
    d = XtX.from_array(x)
    g = XtX.design_groups(d, np.arange(len(x)) % 100)
    np.testing.assert_allclose(_within(d, g), _within(x, g), atol=1e-8)


def test_remote_helpers():
    duckdb = pytest.importorskip("duckdb")
    from formulaic import model_matrix

    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT i % 7 AS g, sin(i) AS x, cos(i) AS y FROM range(1000) t(i)")
        d = model_matrix("~ x", con.table("d"), materializer=XtX.FormulaicMaterializer)
        y = d.column("y")
        i = np.arange(1000)
        x = np.column_stack([np.ones(len(i)), np.sin(i)])
        ref = _fit(XtX.from_array(x), np.cos(i))
        start = len(d._log)
        fit = _fit(d, y)
        assert len(d._log) == start + 4
        for a, b in zip(fit, ref):
            np.testing.assert_allclose(a, b, atol=1e-10)
        ref = _within(d, XtX.design_groups(d, "g"))
        start = len(d._log)
        gram = _within(d, XtX.design_groups(d, "g", lazy=True))
        assert len(d._log) == start + 1
        np.testing.assert_allclose(gram, ref, atol=1e-10)
        start = len(d._log)
        a = d.crossprod()
        assert a.shape == (2, 2) and a[0, 0] == 1000
        assert len(d._log) == start + 1


def test_sweeps_and_cleanup():
    duckdb = pytest.importorskip("duckdb")
    from formulaic import model_matrix

    def sweeps(z, groups):
        for g in groups:
            z = z - g @ ((g.T @ z) / g.counts[:, None])
        return z.T @ z

    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT i % 7 AS g, i % 5 AS h, sin(i) AS x FROM range(1000) t(i)")
        d = model_matrix("~ x", con.table("d"), materializer=XtX.FormulaicMaterializer)
        g, h = [XtX.design_groups(d, k) for k in ("g", "h")]

        def scores(z):
            means = (g.T @ z) / g.counts[:, None]
            s = h.T @ (z - g @ means)
            return s.T @ s

        expected = scores(d)
        ref = sweeps(d, [g, h, g])
        g, h = [XtX.design_groups(d, k, lazy=True) for k in ("g", "h")]
        start = len(d._log)
        out = dict(scores=scores(d))
        assert len(d._log) == start + 1
        np.testing.assert_allclose(out["scores"], expected, atol=1e-9)
        start = len(d._log)
        out = dict(gram=sweeps(d, [g, h, g]))
        np.testing.assert_allclose(out["gram"], ref, atol=1e-9)
        assert len(d._log) == start + 1 and "WITH __xtx_grp" in d._log[-1]
        assert not any(row[0].startswith("__xtx_grp") for row in con.sql("SHOW TABLES").fetchall())
        sizes = []
        for count in (4, 8):
            start = len(d._log)
            sweeps(d, [g, h] * count)
            assert len(d._log) == start + 1
            sizes.append(len(d._log[-1]))
        assert sizes[1] < 2.5 * sizes[0]  # linear growth, allowing for wider identifiers
        with pytest.raises(np.linalg.LinAlgError):
            a = sweeps(d, [g, h])
            np.linalg.inv(a - a)
        assert not any(row[0].startswith("__xtx_grp") for row in con.sql("SHOW TABLES").fetchall())


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("width", [1, 3, 16])
def test_group_sums_memory_order(threads, width):
    rng = np.random.default_rng(4)
    x = rng.normal(size=(36000, width))
    codes = rng.integers(1, 50, size=len(x), dtype=np.int32)
    g = XtX.design_groups(x, codes)
    old = XtX.options(threads=threads)
    try:
        expected = g.T @ np.asfortranarray(x)
        np.testing.assert_array_equal(XtX.design_statistic(x, by=g).values, expected)
        np.testing.assert_array_equal(g.T @ x[:, ::-1], expected[:, ::-1])
    finally:
        XtX.options(**old)
