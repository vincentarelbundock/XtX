"""One row partition for standalone, ordinary and prepared grouping."""

import gc
import weakref

import numpy as np
import pytest

import XtX


def _scores(X, u):
    return dict(s=X.T @ u, alias=X.T @ u, total=np.sum(u))


def _meat(s, alias):
    return dict(V=s.T @ alias)


def test_raw_group_partition_owns_only_its_keys():
    X = np.arange(8.).reshape(4, 2)
    source = weakref.ref(X)
    key = np.array([2, 1, 2, 1])
    g = XtX.design_groups(X, key)
    key[:] = 0
    with pytest.raises(ValueError):
        g.codes.flags.writeable = True
    means = XtX.design_statistic(X, "mean", by=g)
    np.testing.assert_array_equal(g @ means, [[2., 3.], [4., 5.], [2., 3.], [4., 5.]])
    del X
    gc.collect()
    assert source() is None
    with pytest.raises(ValueError, match="column"):
        XtX.design_groups(np.eye(2), "missing")


def test_group_binding_reuses_codes_and_preserves_declared_levels(monkeypatch):
    X = np.arange(8.).reshape(4, 2)
    u = np.arange(1., 5.)
    levels = np.array([2, 3, 1])
    g = XtX.design_groups(X, [2, 1, 2, 1], levels={"id": levels})
    levels[:] = 0
    np.testing.assert_array_equal(g.counts, [2, 0, 2])
    plan = XtX.design_compile(_scores, coefficients=None, rows="u")
    owned = XtX.design_own(X)
    monkeypatch.setattr(XtX._core, "key_groups", lambda *a: pytest.fail("recoded a grouping"))
    step = plan.bind(owned, by=g)
    final = plan.bind(owned, by=g, then=_meat)
    indicator = np.array([[1, 0, 0], [0, 0, 1], [1, 0, 0], [0, 0, 1]])
    for v in (u, -u):
        scores = indicator.T @ (X * v[:, None])
        out = step(u=v, outputs=["alias", "s"])
        np.testing.assert_array_equal(out["keys"], [2, 3, 1])
        np.testing.assert_array_equal(out["alias"], scores)
        out["keys"][:] = out["alias"][:] = 0
        np.testing.assert_array_equal(out["s"], scores)
        np.testing.assert_array_equal(final(u=v)["V"], scores.T @ scores)


def test_named_composite_keys_and_index_mismatch():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"firm": pd.Categorical(["a", "b", "b", "a"], categories=["z", "b", "a"]),
                          "year": [2, 1, 2, 2], "x": [4., 7., 3., 2.]}, index=list("abcd"))
    g = XtX.design_groups(frame, ["firm", "year"], lazy=True)
    X = XtX.from_array(frame[["x"]])
    step = XtX.design_prepare(_scores, X, coefficients=None, rows="u", by=g)
    out = step(u=np.ones(4))
    assert out["keys"].tolist() == [("b", 1), ("b", 2), ("a", 2)]
    np.testing.assert_array_equal(out["s"], [[7.], [3.], [6.]])
    with pytest.raises(ValueError, match="row"):
        XtX.design_prepare(_scores, X[::-1], coefficients=None, rows="u", by=g)


def test_alignment_uses_selection_even_without_an_index():
    X = XtX.from_array(np.eye(4))
    g = XtX.design_groups(X[[0, 2, 3]], [1, 1, 2])
    plan = XtX.design_compile(_scores, coefficients=None, rows="u")
    plan.bind(X[[0, 2, 3]], by=g)
    for other in (X, X[[0, 1, 2]], X[[2, 0, 3]]):
        with pytest.raises(ValueError, match="row"):
            plan.bind(XtX.design_own(other), by=g)
        with pytest.raises(ValueError, match="row"):
            g.T @ other
    unmatched = XtX.design_groups(X, [1, 2, 1, 3], levels={"id": [1, 2]})
    with pytest.raises(ValueError, match="without a group"):
        plan.bind(X, by=unmatched)


def _mapped_moments(X, Z, u, w):
    return dict(total=np.sum(u), score=X.T @ u, gram=X.T @ (w[:, None] * X),
                mixed=X.T @ (w[:, None] * Z), alias=X.T @ (X * w[:, None]))


def test_grouped_mapped_moments_rebind_and_select_outputs():
    pd = pytest.importorskip("pandas")
    from _frames import design_matrix

    previous = XtX.options(threads=1)
    try:
        plan = XtX.design_compile(_mapped_moments, designs=("X", "Z"), coefficients=None, rows=("u", "w"))
        # Both sizes allow an ungrouped intercept margin. With 8 or 12
        # groups only the longer input can use one, on f in X and g in Z.
        for n in (4099, 383):
            i = np.arange(n)
            f, g = 12 * i // n, (i + i // 7) % 3
            x, z = i % 9 - 4., i % 5 - 2.
            same = np.flatnonzero((f == 1) & (g == 1))[:3]
            x[same] = 1.
            key = (17 * i + i // 13) % 7
            data = pd.DataFrame(dict(x=x, z=z, f=pd.Categorical(f), g=pd.Categorical(g), id=key))
            X = design_matrix("~ x + f + g + x:f", data)
            Z = design_matrix("~ g + f + x + z + x:f", data)
            F, G = np.eye(12)[f, 1:], np.eye(3)[g, 1:]
            A = np.column_stack((np.ones(n), x, F, G, x[:, None] * F))
            B = np.column_stack((np.ones(n), G, F, x, z, x[:, None] * F))
            u, w = (i % 13 - 6.) / 2, i % 11 - 5.
            owned = XtX.design_own({"X": X, "Z": Z})
            plain = plan.bind(owned)
            np.testing.assert_array_equal(plain(u=u, w=w)["mixed"], A.T @ (w[:, None] * B))

            adjacent = XtX.design_groups(data, "f")
            ids = [5, 7, 0, 4, 6, 2, 3, 1]  # 7 is empty
            shuffled = XtX.design_groups(data, "id", levels={"id": ids})
            for by, code, labels in ((adjacent, f, np.arange(12)), (shuffled, key, ids)):
                step = plan.bind(owned, by=by)
                out = step(u=u, w=w)
                np.testing.assert_array_equal(out["keys"], labels)
                np.testing.assert_array_equal(out["alias"], out["gram"])
                assert not np.shares_memory(out["alias"], out["gram"])
                for j, label in enumerate(labels):
                    take = code == label
                    M = A[take]
                    assert out["total"][j] == np.sum(u[take])
                    np.testing.assert_array_equal(out["score"][j], M.T @ u[take])
                    np.testing.assert_array_equal(out["gram"][j], M.T @ (w[take, None] * M))
                    np.testing.assert_array_equal(out["mixed"][j], M.T @ (w[take, None] * B[take]))
                np.testing.assert_array_equal(step(u=u, w=-w, outputs="alias")["alias"], -out["gram"])

            # Three identical rows contribute exactly one outer product.
            # Revisit the first grouping with both design names bound to X.
            bad = np.zeros(n)
            bad[same] = [2.**100, 1., -2.**100]
            bad[0] = 5.
            step = plan.bind({"X": X, "Z": X}, by=adjacent)
            out = step(u=u, w=bad)
            target = np.zeros((12, A.shape[1], A.shape[1]))
            target[0] = 5 * np.outer(A[0], A[0])
            target[1] = np.outer(A[same[0]], A[same[0]])
            np.testing.assert_array_equal(out["gram"], target)
            np.testing.assert_array_equal(out["mixed"], target)
            np.testing.assert_array_equal(step(u=u, w=bad, outputs="gram")["gram"], target)
            np.testing.assert_array_equal(plain(u=u, w=-w)["gram"], A.T @ (-w[:, None] * A))
    finally:
        XtX.options(**previous)
