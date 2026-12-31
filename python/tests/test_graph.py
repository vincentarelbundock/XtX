"""Scoped fusion, including helpers defined outside the scope."""

import numpy as np
import pytest

import XtX
from XtX import _core, _plan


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
    expected = _fit(d, y)
    with XtX.design_fuse() as out:
        beta, v, rss = _fit(d, y)
        unused = np.linalg.solve(v, out.input(np.zeros(7)))
        out.output(b=beta, se=np.sqrt(np.diag(v)), rss=rss)
        plan = out.explain(out.outputs)
        assert plan[unused.number][-1] == -1
        assert sum(name == "inv" for _, name, _ in plan) == 1
        assert sum(name == "power" for _, name, _ in plan) == 1
    for a, b in zip(out.values(), [expected[0], np.sqrt(np.diag(expected[1])), expected[2]]):
        np.testing.assert_allclose(a, b)
    assert isinstance(out["b"], np.ndarray)
    with pytest.raises(RuntimeError, match="finished"):
        np.asarray(beta)


def test_blocked(monkeypatch):
    x = np.random.default_rng(7).normal(size=(70000, 4)) + 1e8
    d = XtX.from_array(x)
    g = XtX.design_groups(d, np.arange(len(x)) % 100)
    expected = _within(x, g)
    # The means are looked up for a block of rows at a time.
    rows, lookup = [], _core.group_lookup

    def spy(values, codes):
        rows.append(len(codes))
        return lookup(values, codes)

    monkeypatch.setattr(_core, "group_lookup", spy)
    with XtX.design_fuse() as out:
        out.output(gram=_within(x, g), design=_within(d, g))
        assert sum(name == "within_gram" for _, name, _ in out.explain(out.outputs)) == 2
    assert max(rows) < len(x) and sum(rows) == 2 * len(x)
    for value in out.values():
        np.testing.assert_allclose(value, expected, atol=1e-8)


def test_cleanup_and_validation():
    d = XtX.from_array(np.eye(3))
    with pytest.raises(ValueError, match="unique"):
        with XtX.design_fuse() as out:
            out.output(a=d.crossprod())
            out.output(a=0)
    with pytest.raises(np.linalg.LinAlgError):
        with XtX.design_fuse() as out:
            a = d.crossprod()
            out.output(b=np.linalg.inv(a - a))
    np.testing.assert_array_equal(d.crossprod(), np.eye(3))
    for graph, state in [([0, 0, 1, 0], [1]), ([0, 0, 1], [1]), ([0, 0, -1], [1]), ([0, 2, 0], [1]), ([0, 0, 0], [32]),
                         ([0, 0, 1, -1], [1]), ([0, 0, 0, 0], [1]), ([], [1]), ([0, 0, 1, 2**40], [1])]:
        with pytest.raises((ValueError, OverflowError)):  # (2**40 does not fit in a long of Windows)
            _core.plan(graph, state, [], [None] * len(state))
    with pytest.raises(ValueError):
        _core.plan([0, 0, 0], [1], [(_plan.TYPE["scaled"], 2, 5, 1, -2, -1)], [None])


def test_remote_helpers(monkeypatch):
    # Exercise the ordered fallback even when experimental row SQL is enabled.
    monkeypatch.delenv("XTX_SQL_ROWS", raising=False)
    duckdb = pytest.importorskip("duckdb")
    from formulaic import model_matrix

    with duckdb.connect() as con:
        con.execute("CREATE TABLE d AS SELECT i % 7 AS g, sin(i) AS x, cos(i) AS y FROM range(1000) t(i)")
        d = model_matrix("~ x", con.table("d"), materializer=XtX.FormulaicMaterializer)
        y = d.column("y")
        ref = _fit(d, y)
        start = len(d._log)
        with XtX.design_fuse() as out:
            b, v, rss = _fit(d, y)
            unused = d.sum()
            assert len(d._log) == start
            out.output(fit=(b, v, rss))
        # Gram, RHS, residual-weighted Gram and RSS. The unused sum is skipped.
        assert len(d._log) == start + 4
        for a, b in zip(out["fit"], ref):
            np.testing.assert_allclose(a, b, atol=1e-10)
        g = XtX.design_groups(d, "g")
        ref = _within(d, g)
        start = len(d._log)
        with XtX.design_fuse() as out:
            out.output(gram=_within(d, g))
        assert len(d._log) == start + 1
        np.testing.assert_allclose(out["gram"], ref, atol=1e-10)
        start = len(d._log)
        with XtX.design_fuse() as out:
            a = d.crossprod()
            assert a.shape == (2, 2) and len(d._log) == start
            out.compute(a)
            out.output(a=a, b=a[0, 0])
        assert len(d._log) == start + 1
        assert out["b"] == 1000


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
        start = len(d._log)
        with XtX.design_fuse() as out:
            out.output(scores=scores(d))
        assert len(d._log) == start + 1
        np.testing.assert_allclose(out["scores"], expected, atol=1e-9)
        ref = sweeps(d, [g, h, g])
        start = len(d._log)
        with XtX.design_fuse() as out:
            out.output(gram=sweeps(d, [g, h, g]))
        np.testing.assert_allclose(out["gram"], ref, atol=1e-9)
        assert len(d._log) == start + 1 and "WITH __xtx_grp" in d._log[-1]
        assert not any(row[0].startswith("__xtx_grp") for row in con.sql("SHOW TABLES").fetchall())
        sizes = []
        for count in (4, 8):
            start = len(d._log)
            with XtX.design_fuse() as out:
                out.output(gram=sweeps(d, [g, h] * count))
            assert len(d._log) == start + 1
            sizes.append(len(d._log[-1]))
        assert sizes[1] < 2.5 * sizes[0]  # linear growth, allowing for wider identifiers
        with pytest.raises(np.linalg.LinAlgError):
            with XtX.design_fuse() as out:
                a = sweeps(d, [g, h])
                out.output(b=np.linalg.inv(a - a))
        assert not any(row[0].startswith("__xtx_grp") for row in con.sql("SHOW TABLES").fetchall())


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("width", [1, 3, 16])
def test_group_sums_memory_order(threads, width):
    rng = np.random.default_rng(4)
    x = rng.normal(size=(36000, width))
    codes = rng.integers(1, 50, size=len(x), dtype=np.int32)
    expected = _core.group_sum(codes, 49, np.asfortranarray(x), threads)
    np.testing.assert_array_equal(_core.group_sum(codes, 49, x, threads), expected)
    np.testing.assert_array_equal(_core.group_sum(codes, 49, x[:, ::-1], threads), expected[:, ::-1])


def test_a_block_belongs_to_its_thread_and_ends_everywhere():
    import contextvars
    import gc
    import threading

    d = XtX.from_array(np.arange(6.0).reshape(3, 2))
    expected = d.crossprod()

    def block(results):
        with XtX.design_fuse() as out:
            out.output(a=d.crossprod())
            results.append(out)
            yield

    def in_thread(f):
        t = threading.Thread(target=f)
        t.start()
        t.join()

    def finish_elsewhere():
        results = []
        g = block(results)
        next(g)
        contextvars.copy_context().run(lambda: next(g, None))
        np.testing.assert_array_equal(results[0]["a"], expected)
        assert type(d.crossprod()) is np.ndarray

    def collect_elsewhere():
        held = [block([])]
        next(held[0])
        in_thread(lambda: (held.clear(), gc.collect()))
        assert type(d.crossprod()) is np.ndarray

    for f in (finish_elsewhere, collect_elsewhere):
        contextvars.copy_context().run(f)

    seen = []
    with XtX.design_fuse():
        context = contextvars.copy_context()  # (as asyncio.to_thread(), and the threads of free-threaded Python)
        in_thread(lambda: context.run(lambda: seen.append(d.crossprod())))
    np.testing.assert_array_equal(seen[0], expected)
    seen = context.run(d.crossprod)  # (a task that started in the block and runs after it)
    np.testing.assert_array_equal(seen, expected)


def test_operations_with_one_name_stay_apart():
    """np.add.reduce and np.add.accumulate are both `add`, J.sum() and np.sum(J) are both `sum`: each has its value."""
    pd, model_matrix = pytest.importorskip("pandas"), pytest.importorskip("formulaic").model_matrix
    rng = np.random.default_rng(3)
    d = pd.DataFrame({"x": rng.normal(size=20), "f": rng.choice(list("ab"), 20)})
    D = model_matrix("~ x + f", d, materializer=XtX.FormulaicMaterializer).__wrapped__
    D0 = D.model_spec.get_model_matrix(d.assign(x=d.x + 1)).__wrapped__
    b, A = np.array([1.0, 2.0, 3.0]), rng.normal(size=(3, 3))

    def values(lazy):
        e, J, M = D @ b, D - D0, lazy(A)
        return dict(reduce=np.add.reduce(e), accumulate=np.add.accumulate(e), square=e * e,
                    outer=np.multiply.outer(e, e), columns=J.sum(), total=np.sum(J), means=J.mean(), mean=np.mean(J),
                    same=np.transpose(M, (0, 1)) @ M, cross=np.transpose(M) @ M,
                    axes=np.transpose(M, axes=(0, 1)) @ M)

    expected = values(lambda x: x)
    with XtX.design_fuse() as out:
        out.output(**values(out.input))
        M = out.input(np.ones((2, 3)))
        assert np.transpose(M, (0, 1)).shape == (2, 3) and np.transpose(M).shape == (3, 2)
    for name, value in expected.items():
        np.testing.assert_allclose(out[name], value, rtol=1e-12, err_msg=name)
