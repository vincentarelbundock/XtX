"""Public results against independently expanded columns and exact residuals."""

import pickle
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix
from numpy.testing import assert_array_equal

import XtX


@pytest.fixture(autouse=True)
def one_thread():
    old = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**old)


def _weighted(X, w):
    return dict(G=X.T @ (w[:, None] * X))


def _worked(x, f):
    return XtX.from_blocks([
        dict(names=["Intercept"]),
        dict(names=["x"], values=[x]),
        dict(names=["f[T.B]", "f[T.C]"], codes=f, positions=[1, 2]),
        dict(names=["x:f[T.B]", "x:f[T.C]"], values=[x], codes=f, positions=[1, 2]),
    ], n=len(x))


def test_direct_formula_and_snapshot_against_hand_expansion():
    x = np.array([2., 3., 7., 4., 5., 9.])
    f = np.array([0, 1, 2, 0, 1, 2])
    dense = np.array([[1., 2, 0, 0, 0, 0], [1., 3, 1, 0, 3, 0], [1., 7, 0, 1, 0, 7],
                      [1., 4, 0, 0, 0, 0], [1., 5, 1, 0, 5, 0], [1., 9, 0, 1, 0, 9]])
    direct = _worked(x, f)
    formula = design_matrix("~ x * f", pd.DataFrame(dict(x=x, f=list("ABCABC"))))
    assert direct.columns == formula.columns
    b, w = np.arange(6.), np.array([1., -2., 3., -4., 5., -6.])
    expected = dense.T @ (w[:, None] * dense)
    plan = XtX.design_compile(_weighted, coefficients=None, rows="w")
    for X in (direct, formula):
        assert_array_equal(np.asarray(X), dense)
        assert_array_equal(X @ b, dense @ b)
        assert_array_equal(_weighted(X, w)["G"], expected)
        assert_array_equal(plan.bind(X)(w=w)["G"], expected)

    saved = XtX.design_own(direct)
    restored = pickle.loads(pickle.dumps(direct))
    x[:] += 1
    changed = dense.copy()
    changed[:, 1] += 1
    changed[:, 4:] += dense[:, 2:4]
    for X in (saved, restored):
        assert_array_equal(plan.bind(X)(w=w)["G"], expected)
    assert_array_equal(plan.bind(direct)(w=w)["G"], changed.T @ (w[:, None] * changed))


def test_masked_block_inputs_respect_explicit_exclusions():
    x = np.array([1, 99, 3])
    masked = np.ma.array(x, mask=[False, True, False])
    X = XtX.from_blocks([dict(names=["x"], values=[x]), dict(names=["m"], values=[masked])], n=3)
    assert_array_equal(np.asarray(X), [[1., 1.], [99., np.nan], [3., 3.]])
    repeated = XtX.from_blocks([dict(names=["m"], values=[masked]),
                                dict(names=["m2"], values=[masked.view()])], n=3)
    assert len(repeated._structure.buffers) == 1
    hidden = np.ma.array(np.array([[10**500], [3]], dtype=object), mask=[[True], [False]])
    assert_array_equal(np.asarray(XtX.Design(dense=hidden)), [[np.nan], [3.]])
    direct = XtX.Design(dense=masked[:, None])
    assert_array_equal(np.asarray(direct), [[1.], [np.nan], [3.]])
    assert not XtX.design_finite(direct)
    with pytest.raises(ValueError):
        XtX.qr(direct)
    assert not XtX.design_finite(X)
    assert_array_equal(XtX.design_statistic(masked, "nobs"), [2])
    assert_array_equal(XtX.design_statistic(masked, "nobs", by=[0, 0, 1]).values, [[1], [1]])
    with pytest.raises(ValueError):
        XtX.design_own(X)

    block = dict(names=["m"], values=[masked], codes=np.ma.array([0, 1, 0], mask=masked.mask))
    with pytest.raises(ValueError, match="codes"):
        XtX.from_blocks([block], n=3)
    with pytest.raises(ValueError, match="valid"):
        XtX.from_blocks([block], valid=np.ma.array([True, False, True], mask=masked.mask))
    kept = XtX.from_blocks([block], valid=[True, False, True])
    assert_array_equal(np.asarray(kept), [[1.], [3.]])


def test_same_domain_different_membership_and_support():
    # Keep C in every schema, even on a second binding without C.
    plan = XtX.design_compile(_weighted, coefficients=None, rows="w")
    w = np.array([1., -2., 3., 4., -5., 6.])
    for f, h in (([0, 1, 2, 0, 1, 2], [1, 2, 0, 2, 0, 1]),
                 ([0, 1, 0, 1, 1, 0], [1, 0, 0, 1, 0, 1])):
        f, h = np.array(f), np.array(h)
        X = XtX.from_blocks([
            dict(names=["B", "C"], codes=f, positions=[1, 2]),
            dict(names=["A", "C2"], codes=f, positions=[0, 2]),
            dict(names=["HB", "HC"], codes=h, positions=[1, 2]),
        ], n=len(f))
        first, other, separate = (t.components[0] for t in X._structure.terms)
        assert first.var == other.var != separate.var
        assert first.codes is other.codes
        assert not np.array_equal(first.cmap, other.cmap)
        dense = np.column_stack([f == 1, f == 2, f == 0, f == 2, h == 1, h == 2]).astype(float)
        expected = dense.T @ (w[:, None] * dense)
        assert_array_equal(_weighted(X, w)["G"], expected)
        assert_array_equal(plan.bind(X)(w=w)["G"], expected)


def test_compiled_layout_tracks_factor_aliases_across_bindings(monkeypatch):
    from XtX import _core

    execute = _core.tile_expr
    caches = []

    def track(*args):
        caches.append(args[-1])
        return execute(*args)

    monkeypatch.setattr(_core, "tile_expr", track)
    plan = XtX.design_compile(_weighted, coefficients=None, rows="w")
    f = np.tile(np.arange(12), 2)
    h = np.repeat(np.arange(12), 2)
    x = np.arange(1., len(f) + 1)
    w = np.where(f % 2, -x, x)

    def design(g):
        # The same widths and number of partitions, but the middle term
        # shares its partition with either the first or the last term.
        X = XtX.from_blocks([
            dict(names=[f"f{i}" for i in range(12)], codes=f),
            dict(names=[f"x{i}" for i in range(12)], values=[x], codes=g),
            dict(names=[f"h{i}" for i in range(12)], codes=h),
        ], n=len(f))
        eye = np.eye(12)
        return X, np.column_stack([eye[f], x[:, None] * eye[g], eye[h]])

    left, A = design(f)
    right, B = design(h)
    plan.bind(A)(w=w)
    grouped = plan.bind(left, by=f)(w=w)
    assert caches[0] is None
    for key, gram in zip(grouped["keys"], grouped["G"]):
        use = f == key
        assert_array_equal(gram, A[use].T @ (w[use, None] * A[use]))
    first, second = plan.bind(left), plan.bind(right)
    for step, dense, weights in ((first, A, w), (second, B, w), (first, A, -w)):
        assert_array_equal(step(w=weights)["G"], dense.T @ (weights[:, None] * dense))
    assert caches[2] is not None
    assert caches[1] is caches[2] is caches[3] is caches[4]

    restored = pickle.loads(pickle.dumps(plan))
    assert_array_equal(restored.bind(right)(w=w)["G"], B.T @ (w[:, None] * B))
    assert caches[-1] is not None and caches[-1] is not caches[2]


def test_group_two_designs_and_raw_matrix_with_empty_level():
    def scores(X, Z, M, u):
        return dict(x=X.T @ u, z=Z.T @ u, m=M.T @ u)

    x, f = np.array([3., 7., 2., 1.]), np.array([1, 2, 0, 1])
    X = _worked(x, f)
    Z = XtX.from_blocks([dict(names=["A", "B", "C"], codes=f)], n=len(x))
    M = np.column_stack([x, np.ones_like(x)])
    g = XtX.design_groups(M, f, levels={"id": [1, 2, 0, 3]})
    step = XtX.design_prepare(scores, dict(X=X, Z=Z, M=M), coefficients=None, rows="u", by=g)
    u = np.array([1., -2., 4., -3.])
    result = step(u=u)
    assert_array_equal(result["keys"], [1, 2, 0, 3])
    z = np.eye(3)[f]
    indicator = np.eye(4)[[0, 1, 2, 0]]
    dense = np.column_stack([np.ones_like(x), x, z[:, 1:], x[:, None] * z[:, 1:]])
    for key, matrix in (("x", dense), ("z", z), ("m", M)):
        expected = indicator.T @ (u[:, None] * matrix)
        assert_array_equal(result[key], expected)
        assert_array_equal(g @ result[key], indicator @ expected)


def test_indicator_numeric_cancellation():
    def plain(X):
        return dict(G=X.T @ X)

    frame = pd.DataFrame(dict(f=list("aaab"), x=[2.**54, 1., -2.**54, 0.]))
    X = design_matrix("~ 0 + f + x", frame)
    step = XtX.design_prepare(plain, X, coefficients=None)
    for gram in (plain(X)["G"], step()["G"]):
        assert gram[0, 2] == gram[2, 0] == 1.


@pytest.mark.parametrize("power", [100, 550])
def test_signed_squares_cancel_across_exponents(power):
    # (2**550 + 2**510)**2 - 2**1020 + 1 - (2**1100 + 2**1061) = 1.
    x = np.array([2.**power * (1 + 2.**-40), 2.**(power-40), 1., 2.**power])
    w = np.array([1., -1., 1., -(1 + 2.**-39)])
    blocks = XtX.from_blocks([dict(names=["x"], values=[x]),
                              dict(names=["B"], codes=[1, 0, 1, 0], positions=[1])], n=4)
    dense = XtX.from_array(np.column_stack([x, [1., 0., 1., 0.]]))
    expected = float(sum(Fraction(float(a))**2 * Fraction(float(b)) for a, b in zip(x, w)))
    assert expected == 1.
    for X in (blocks, dense):
        assert _weighted(X, w)["G"][0, 0] == expected
        if power == 100:  # Within the input range of a prepared binding.
            step = XtX.design_prepare(_weighted, X, coefficients=None, rows="w")
            assert step(w=w)["G"][0, 0] == expected


def test_rounding_at_both_ends_of_binary64():
    tiny = 2.**-1074
    a, t = 2.**-1002, 2.**-36
    for x, w in (
        ([tiny, tiny, tiny], [.5, -.5, -1/64]),
        ([tiny, tiny], [1., .5]),
        ([tiny, tiny], [2., .5]),
        ([a*(1-t), -a*(1-2.**-20)], [1+t, 1.]),
    ):
        want = float(sum(Fraction(u)*Fraction(v) for u, v in zip(x, w)))
        for actual in ((XtX.from_array(np.array([x])) @ np.array(w))[0],
                       (XtX.from_array(np.array(x)[:, None]).T @ np.array(w))[0]):
            assert actual == want and np.signbit(actual) == np.signbit(want)

    top = np.finfo(float).max
    matrix = np.array([[2., 0., 0.], [2., -2., 1.]], order="F")
    w = np.array([top, top, 1.])
    assert_array_equal(XtX.from_array(matrix) @ w, [np.inf, 1.])
    assert_array_equal(XtX.from_array(matrix.T.copy(order="F")).T @ w, [np.inf, 1.])
    # Two quarter-ulp losses reach the overflow midpoint together.
    assert (XtX.from_array(np.ones((1, 3))) @ np.array([top, 2.**969, 2.**969]))[0] == np.inf


def test_a_nonzero_blas_result_can_still_lose_a_unit():
    x = np.array([1., 1., 1., 1., 2.])
    w = np.array([2.**60, 1., -2.**60, 4096., np.finfo(float).tiny/4])
    X = XtX.from_array(x[:, None])
    expected = float(sum(Fraction(float(a))**2 * Fraction(float(b)) for a, b in zip(x, w)))
    assert _weighted(X, w)["G"][0, 0] == expected == 4097.


def test_grouped_weights_must_follow_known_row_order():
    X = XtX.from_array(pd.DataFrame({"x": [1., 10.]}, index=["a", "b"]))
    w = pd.Series([1., 2.], index=["a", "b"])
    for by in ([0, 0], XtX.design_groups(X, [0, 0])):
        with pytest.raises(ValueError, match="row indexes"):
            X.crossprod(by=by, weights=w[::-1])
        for stat in ("sum", "var"):
            with pytest.raises(ValueError, match="row indexes"):
                XtX.design_statistic(X, stat, by=by, weights=w[::-1])
        assert_array_equal(X.crossprod(by=by, weights=w), [[[201.]]])
        assert_array_equal(XtX.design_statistic(X, "sum", by=by, weights=w.to_numpy()).values, [[21.]])


def test_group_batch_preserves_the_range_of_a_single_scale():
    X = XtX.from_array(np.array([[2.**200], [8.]]))
    Z = XtX.from_array(np.array([[2.**-200], [16.]]))
    grouped = XtX.design_groups(X, np.array([1, 2]))
    coded = grouped.codes
    assert isinstance(coded.base, bytes) and coded.base is grouped.codes.base
    with pytest.raises(AttributeError):
        coded.base.dtype = np.int16
    coded.dtype = np.int16
    assert_array_equal(grouped.codes, [1, 2])
    for other in (1., np.nan):
        scaled = np.array([[2.**900], [other]]) * X
        full = scaled.crossprod(Z, by=grouped)
        assert_array_equal(full[:, 0, 0], [2.**900, 128. * other])
        assert_array_equal(scaled.crossprod(Z, by=grouped, groups=[0]), full[:1])


def test_grouped_exceptional_products_keep_the_side_of_the_scale():
    for tiny, w, left in ((2.**-1074, .5, True), (2.**-600, 2.**-600, False)):
        full = XtX.from_array(np.array([[tiny, np.inf]]))
        selected = XtX.from_array(np.array([[tiny, np.inf, 3.]]))[:, [0, 1]]
        for X in (full, selected):
            if left:
                got = (w * X).crossprod(X, by=[1])
                assert_array_equal(got, [[[0., np.nan], [np.inf, np.inf]]])
            else:
                got = X.crossprod(w * X, by=[1])
                assert_array_equal(got, [[[0., np.inf], [np.nan, np.inf]]])


def test_ordinary_finite_neighbors_of_exceptional_columns():
    for z, w in (([2.**-1074, 2.**500, np.inf], .5),
                 ([1 + 2.**-52, 1 + 2.**-51, np.inf], 1.25)):
        X = XtX.from_array(np.array([z]))
        G = (w * X).crossprod(X)
        assert G[0, 1] == G[1, 0]
        if w == .5:
            assert G[0, 1] == 2.**-575


def test_grouped_exceptional_cell_replays_finite_inputs_too():
    X = XtX.from_array(np.array([[1.], [0.]]))
    Y = XtX.from_array(np.array([[1.], [2.]]))
    w = np.array([np.inf, np.finfo(float).max])
    # The second row contributes 0 * Inf after scaling the right operand.
    assert_array_equal(X.crossprod(w[:, None] * Y, by=[1, 1]), [[[np.nan]]])


def test_exceptional_group_keeps_other_groups_compensated():
    X = XtX.from_blocks([dict(names=["Intercept"])], n=4)
    by = XtX.design_groups(X, [1, 2, 2, 2])
    w = np.array([np.nan, 2.**60, 1., -2.**60])
    full = X.crossprod(by=by, weights=w)
    assert_array_equal(full[:, 0, 0], [np.nan, 1.])
    assert_array_equal(X.crossprod(by=by, weights=w, groups=[1]), full[1:])


def test_unused_design_retains_shape_and_alignment_only():
    def scores(X, Z, u):
        return dict(z=Z.T @ u, s=X.T @ u)

    def meat(s):
        return dict(G=s.T @ s)

    def total(X, Z, u):
        return dict(t=np.sum(u))

    X = XtX.from_array(np.array([[1.], [2.], [3.]]))
    Z = np.full((3, 2), np.nan)
    u = np.ones(3)
    plan = XtX.design_compile(scores, designs=("X", "Z"), coefficients=None, rows="u")
    # Z is the first compiled slot but the second stage never reads it.
    step = plan.bind({"Z": Z, "X": X}, by=[1, 2, 1], then=meat)
    assert_array_equal(step(u=u)["G"], [[20.]])
    with pytest.raises(ValueError):
        plan.bind({"Z": Z, "X": X})  # Z would be selectable.

    # Even the sole row-count anchor can be dormant, but all rows must align.
    step = XtX.design_prepare(total, {"X": Z, "Z": X}, coefficients=None, rows="u")
    assert step(u=u)["t"] == 3.
    with pytest.raises(ValueError, match="rows"):
        XtX.design_prepare(total, {"X": X, "Z": X[::-1]}, coefficients=None, rows="u")


def test_signed_weights_use_one_sum_rule_for_both_halves_of_a_mean():
    weights = np.array([2.**54, 1., -2.**54, 1.])
    X = XtX.from_array(np.ones((4, 2)))
    for D in (X, X * 2):
        expected = np.asarray(D)[0]
        assert_array_equal(D.mean(weights=weights), expected)
        assert_array_equal(XtX.design_statistic(D, "mean", weights=weights), expected)
        grouped = XtX.design_statistic(D, "mean", by=[1, 1, 1, 1], weights=weights)
        assert_array_equal(grouped.to_numpy(), expected[None, :])


def test_same_borrowed_combination_uses_one_symmetric_triangle():
    X = XtX.from_array(np.array([[3., 5.], [0., 0.]]))
    J = X - XtX.from_array(np.zeros((2, 2)))
    G = J.T @ (np.array([.1, 1.])[:, None] * J)
    assert_array_equal(G, G.T)
    np.testing.assert_allclose(G, [[.9, 1.5], [1.5, 2.5]])
