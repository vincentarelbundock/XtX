"""Composed layouts retain their numerical and row identities."""
import pickle

import numpy as np
import pandas as pd
import pytest

import XtX


@pytest.fixture(autouse=True)
def one_thread():
    old = XtX.options(threads=1)
    try:
        yield
    finally:
        XtX.options(**old)


def test_signed_contrasts_and_indicators_share_one_membership():
    g = np.array([2, 0, 1, 0])
    h = g[::-1].copy()
    a = np.array([[-1., .5], [2., -1.], [0., 4.]])
    x = np.arange(4.)
    y = x + 3
    ref = np.column_stack([g == 0, a[g, 0]*x, a[g, 0]*y, a[g, 1]*x, a[g, 1]*y, g == 2, h == 2])
    d = XtX.from_blocks([
        dict(names=["a"], codes=g),
        dict(names=["ux", "uy", "vx", "vy"], codes=g.view(), values=[x, y], encoding=a),
        dict(names=["c"], codes=g, positions=[2]),
        dict(names=["other"], codes=h, positions=[2]),
    ], n=4)
    first, product, last, other = [t.components[-1] for t in d._structure.terms]
    assert first.codes is product.codes is last.codes
    assert first.var == product.var == last.var != other.var
    a[:] = 0
    g[:] = 1
    np.testing.assert_array_equal(np.asarray(d), ref)
    np.testing.assert_array_equal(d.crossprod(), ref.T @ ref)
    np.testing.assert_array_equal(np.asarray(d[[1, 0, 1]]), ref[[1, 0, 1]])


def test_sparse_memberships_keep_integer_identity():
    levels = [2**63 + 1, 2**63 + 2]
    codes = np.array([*levels, 3, 2**63], dtype=np.uint64)
    d = XtX.from_blocks([dict(names=[str(i)], codes=codes, positions=[i]) for i in levels], n=4)
    assert d._structure.nvar == 1
    np.testing.assert_array_equal(np.asarray(d), np.eye(4, 2))


def test_explicit_group_order_complete_domain_and_row_gather():
    x = XtX.from_array(pd.DataFrame({"x": np.arange(4.)}, index=list("abcd")))
    g = XtX.design_groups(x, np.array([3, 1, 3, 1]), levels={"g": [3, 2, 1]})
    blocks = [dict(names=["three", "empty", "one"], codes=g),
              dict(names=["score"], codes=g, encoding=[[.5], [-1.], [2.]])]
    ref = np.array([[1., 0., 0., .5], [0., 0., 1., 2.]])[[0, 1, 0, 1]]
    d = XtX.from_blocks(blocks, n=4)
    assert np.shares_memory(d._structure.terms[0].components[0].codes, g.codes)
    assert d._row_origin == x._row_origin
    np.testing.assert_array_equal(np.asarray(d), ref)
    kept = XtX.from_blocks(blocks, valid=[True, False, False, True])
    kept = pickle.loads(pickle.dumps(kept))
    assert kept.index.tolist() == ["a", "d"]
    np.testing.assert_array_equal(kept._row_selection, [0, 3])
    np.testing.assert_array_equal(np.asarray(kept), ref[[0, 3]])
    with pytest.raises(ValueError, match="outside"):
        XtX.from_blocks([dict(names=["extra"], positions=[3], codes=g)], n=4)
    with pytest.raises(ValueError, match="row per group"):
        XtX.from_blocks([dict(names=["z"], encoding=[[1.], [2.]], codes=g)], n=4)
    unmatched = XtX.design_groups(x, np.array([3, 1, 3, 1]), levels={"g": [1]})
    block = [dict(names=["one"], codes=unmatched)]
    with pytest.raises(ValueError, match="without a group"):
        XtX.from_blocks(block, n=4)
    with pytest.raises(ValueError, match="without a group"):
        XtX.from_blocks(block, valid=[False, True, True, True])
    filtered = XtX.from_blocks(block, valid=[False, True, False, True])
    assert filtered.index.tolist() == ["b", "d"]
    np.testing.assert_array_equal(np.asarray(filtered), np.ones((2, 1)))


@pytest.mark.parametrize("block", [
    dict(codes=[0, 2], encoding=[[1.], [2.]]),
    dict(codes=[1, 0], encoding=[[1.], [2.]], positions=[0]),
    dict(codes=[1, 0], encoding=[[1., 2.], [3., 4.]]),
    dict(encoding=[[1.], [2.]]),
])
def test_invalid_encoding(block):
    with pytest.raises(ValueError, match="encoding"):
        XtX.from_blocks([dict(names=["a"], **block)], n=2)


def test_column_stack_reuses_blocks_without_expanding(monkeypatch):
    g = np.array([2, 0, 1, 0])
    x = np.arange(4.)
    d = XtX.from_blocks([dict(names=["g1", "g2"], codes=g, positions=[1, 2])], n=4)
    z = np.asfortranarray([[2., 3.], [1., 4.], [0., 1.], [2., -1.]])
    expected = np.column_stack([g == 1, g == 2, z, x, g == 1, g == 2])
    with monkeypatch.context() as m:
        def fail(*args, **kwargs):
            pytest.fail("Unexpected dense conversion of encoded columns")

        m.setattr(XtX.Design, "to_numpy", fail)
        out = XtX.column_stack([d, z, x, d])
    assert isinstance(out, XtX.Design)
    assert [(s.kind, s.width) for s in out._structure.schema.slots] == [("f", 3), ("n", 2), ("n", 1)]
    assert out._structure.buffers[0].array is d._structure.buffers[0].array
    assert np.shares_memory(z, out._structure.buffers[1].array)
    np.testing.assert_array_equal(np.asarray(out), expected)
    np.testing.assert_array_equal(out.crossprod(), expected.T @ expected)
    np.testing.assert_array_equal(np.asarray(out[[1, 0, 1]]), expected[[1, 0, 1]])
    z[0, 1] = np.nan
    assert not out.structured and np.isnan(np.asarray(out)[0, 3])
    assert isinstance(XtX.column_stack([x, x]), np.ndarray)
    assert isinstance(np.column_stack([d, x]), np.ndarray)


def test_column_stack_selection_repeats_group_alignment_and_mask():
    left = XtX.from_array(np.arange(8.).reshape(4, 2))
    right = XtX.from_array(np.arange(8., 16.).reshape(4, 2))
    group = XtX.design_groups(right, np.array([1, 2, 1, 2]))
    rows = [3, 2, 1, 0]
    out = XtX.column_stack([left[:, [1, 1, 0]], right])
    ref = np.column_stack([np.asarray(left)[:, [1, 1, 0]], np.asarray(right)])
    np.testing.assert_array_equal(np.asarray(out), ref)
    np.testing.assert_array_equal(out.T @ out, ref.T @ ref)
    np.testing.assert_array_equal(out @ np.arange(5.), ref @ np.arange(5.))
    sub = pickle.loads(pickle.dumps(out[rows]))
    np.testing.assert_array_equal(np.asarray(sub), ref[rows])
    with pytest.raises(ValueError, match="same rows"):
        group._check_design(sub)
    with pytest.raises(ValueError, match="same rows"):
        XtX.column_stack([right, sub])
    masked = np.ma.array(np.arange(4), mask=[False, True, False, False])
    np.testing.assert_array_equal(np.asarray(XtX.column_stack([left, masked]))[:, 2], [0., np.nan, 2., 3.])


def test_column_stack_names_and_row_labels():
    data = pd.DataFrame({"x": np.arange(4.)}, index=list("abcd"))
    d = XtX.from_array(data)
    out = XtX.column_stack([d, data.x.rename("x2")])
    assert out.columns == ["x", "x2"] and out.index.equals(data.index)
    with pytest.raises(ValueError, match="indexes"):
        XtX.column_stack([d, data.x.iloc[::-1]])
    with pytest.raises(ValueError, match="same number"):
        XtX.column_stack([d, np.arange(5.)])


def test_column_stack_scaled_terms_preserve_rounding_and_nonfinite_zeros():
    x = np.array([1e308, 1., 2., 3., 1e-300])
    g = np.array([2, 1, 0, 1, 0])
    d = XtX.from_blocks([dict(names=["g1", "g2"], codes=g, positions=[1, 2]),
                         dict(names=["xg1", "xg2"], codes=g, positions=[1, 2], values=[x])], n=5)
    scale = np.array([2., np.inf, np.nan, -1., 1e-100])
    ref = np.column_stack([g == 1, g == 2, (g == 1)*x, (g == 2)*x])
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        out = XtX.column_stack([d * scale, x])
        expected = np.column_stack([ref * scale[:, None], x])
        np.testing.assert_array_equal(np.asarray(out), expected)
        np.testing.assert_array_equal(out.T @ np.ones(5), expected.T @ np.ones(5))
        out = XtX.column_stack([d * scale, d * scale])
        assert out._scale is not None
        np.testing.assert_array_equal(np.asarray(out), np.tile(expected[:, :4], (1, 2)))


def test_mixed_descriptors_share_only_private_scans():
    from XtX._storage import freeze_design

    x = np.arange(5.)
    g = np.array([2, 0, 1, 0, 2])
    z = np.frombuffer((x + 1).tobytes())
    d = XtX.from_blocks([dict(names=["g1", "g2"], codes=g, positions=[1, 2]),
                         dict(names=["x"], values=[x]), dict(names=["z"], values=[z])], n=5)
    joined = XtX.column_stack([XtX.from_array(np.ones((5, 1))), d])
    captured = freeze_design(d)
    assert d.structured and joined.structured and captured.structured
    for v in (0, 2):
        buf = d._structure.buffers[v]
        assert buf.scan is not None
        assert captured._structure.buffers[v] is buf
        assert joined._structure.buffers[v + 1] is buf
    assert d._structure.buffers[1].scan is None
    assert joined._structure.buffers[2].scan is None
    assert captured._structure.buffers[1].scan is not None
    x[0] = np.nan
    assert not d.structured and not joined.structured and captured.structured
    gathered = captured[[4, 1, 4]]
    for new in (gathered, pickle.loads(pickle.dumps(captured))):
        assert all(b.scan is None for b in new._structure.buffers.values())
        assert new.structured
        assert all(b.scan is not None for b in new._structure.buffers.values())
    x[0] = 0.
    assert d.structured and joined.structured


def test_native_proofs_reject_changed_owner_dtype_or_borrowing():
    from XtX import _core

    a = np.frombuffer(np.arange(4.).tobytes())
    checks = [None]
    native = _core.Design(4, 1, [(0, 1, [("n", 0, a)])], checks)
    assert _core.struct_ok(native, _core.TABLE_CAP) and checks[0] is not None
    for other in (np.frombuffer(a.tobytes()), a.copy()):
        with pytest.raises(ValueError, match="Validation"):
            _core.Design(4, 1, [(0, 1, [("n", 0, other)])], checks)
    codes = np.frombuffer(a.base, dtype=np.int32)
    with pytest.raises(ValueError, match="Validation"):
        _core.Design(8, 1, [(0, 1, [("f", 0, codes, np.ones((1, 1)))])], checks)
    with pytest.raises(ValueError, match="Validation"):
        _core.Design(4, 1, [(0, 1, [("n", 0, a)])], [object()])


def test_labeled_inputs_retain_the_order_that_supplied_the_index():
    data = pd.DataFrame({"x": np.arange(4.)}, index=list("aabb"))
    labeled = XtX.from_array(data)
    raw = XtX.from_array(np.arange(4.)[:, None])
    grouped = XtX.design_groups(labeled, np.array([0, 1, 1, 0]))
    out = XtX.column_stack([raw, labeled])
    grouped._check_design(out)
    assert out._row_origin == labeled._row_origin
    values = data.x
    kept = XtX.from_blocks([dict(names=["x"], values=[values])], valid=[True, False, True, True])
    assert kept.index.tolist() == ["a", "b", "b"]
    with pytest.raises(ValueError, match="indexes"):
        XtX.from_blocks([dict(names=["x"], values=[values.iloc[::-1]], codes=grouped)], n=4)
    with pytest.raises(ValueError, match="indexes"):
        XtX.from_blocks([dict(names=["x"], values=[values])], valid=(values > 0).iloc[::-1])


def test_column_stack_materialized_product_freezes_related_inputs():
    x = np.arange(4.)
    scale = np.arange(1., 5.)
    g = np.array([0, 1, 2, 0])
    d = XtX.from_blocks([dict(names=["x"], values=[x]),
                         dict(names=["xg1", "xg2"], codes=g, positions=[1, 2], values=[x])], n=4)
    fixed = np.frombuffer(np.ones(4).tobytes())
    out = XtX.column_stack([d * scale, fixed])
    ref = np.column_stack([x*scale, (g == 1)*x*scale, (g == 2)*x*scale, fixed])
    assert out._owns_storage()
    x[:] = np.nan
    scale[:] = 0.
    np.testing.assert_array_equal(np.asarray(out), ref)
    np.testing.assert_array_equal(out.crossprod(), ref.T @ ref)


def test_prepared_stack_detaches_borrowed_inputs():
    def products(X, w):
        return dict(gram=X.T @ (w[:, None] * X), score=X.T @ w)

    g = np.array([0, 1, 2, 0, 1])
    x = np.arange(5.)
    z = np.asfortranarray(np.column_stack([x, 2*x + 1]))
    d = XtX.from_blocks([dict(names=["a", "b"], codes=g), dict(names=["x"], values=[x])], n=5)
    joined = XtX.column_stack([d, z, d])
    block = np.column_stack([g == 0, g == 1, x])
    w = np.array([1., 0., 2., -3., 4.])
    expected = products(np.column_stack([block, z, block]), w)
    step = XtX.design_prepare(products, joined, coefficients=None, rows=["w"])
    z[:] = np.nan
    x[:] = np.inf
    assert not joined.structured
    result = step(w=w)
    for key in expected:
        np.testing.assert_array_equal(result[key], expected[key])


def test_generated_positions_track_the_source_but_are_not_labels():
    from XtX._storage import freeze_design

    x = np.arange(4.)
    source = XtX.from_array(x[:, None])
    g = XtX.design_groups(source, [0, 1, 0, 1])
    first = XtX.from_blocks([dict(names=["a"], codes=g)], valid=[True, False, True, False])
    rows = [0, 2]
    sub = XtX.design_groups(source[rows], [0, 0])
    second = XtX.from_blocks([dict(names=["b"], codes=sub, values=[x[rows]])], n=2)
    labeled = pd.Series([1., 2.], index=["u", "v"])
    for d in (first, second, freeze_design(second), pickle.loads(pickle.dumps(second))):
        np.testing.assert_array_equal(d.index, rows)
        combined = XtX.column_stack([first, d, labeled])
        assert combined.index.equals(labeled.index)
        gathered = d[[1, 0, 1]]
        np.testing.assert_array_equal(gathered.index, [2, 0, 2])
        XtX.column_stack([gathered, labeled.iloc[[1, 0, 1]]])
        with pytest.raises(ValueError, match="same rows"):
            XtX.column_stack([d, source[rows[::-1]]])
    second.index = np.array(["v", "u"])
    for d in (second, freeze_design(second), pickle.loads(pickle.dumps(second))):
        with pytest.raises(ValueError, match="row indexes"):
            XtX.column_stack([d, labeled])


def test_direct_row_operands_validate_known_labels():
    values = pd.Series([1., 2., 3.], index=list("abc"))
    d = XtX.from_array(values.to_frame())
    bad = values.iloc[::-1]
    group = XtX.design_groups(d, [1, 1, 1])
    for call in (lambda: d * bad, lambda: d / bad, lambda: d.T @ bad,
                 lambda: d.sum(weights=bad), lambda: d.mean(weights=bad),
                 lambda: d.crossprod(weights=bad), lambda: d.crossprod(d * bad, by=group),
                 lambda: d.crossprod(XtX.from_array(bad.to_frame()))):
        with pytest.raises(ValueError, match="row indexes"):
            call()
    with pytest.raises(ValueError, match="same rows"):
        d.T @ d[::-1]
    np.testing.assert_array_equal(d.T @ values, [14.])
    np.testing.assert_array_equal(d.T @ bad.to_numpy(), [10.])
    np.testing.assert_array_equal(d.crossprod(d * values, by=group), [[[36.]]])
    raw = XtX.from_array(np.arange(6.).reshape(3, 2))
    for view in (raw, raw[:, [1]], raw + raw):
        with pytest.raises(ValueError, match="row indexes"):
            d.crossprod(view * bad)
        with pytest.raises(ValueError, match="row indexes"):
            view.crossprod(view / bad, by=group)


def test_selected_stack_omits_unused_scaled_terms_and_rebases_repeats(monkeypatch):
    x = np.arange(6.)
    codes = np.array([0, 1, 2, 0, 1, 2])
    d = XtX.from_blocks([dict(names=["x"], values=[x]),
                         dict(names=["a", "b", "c"], codes=codes, values=[x]),
                         dict(names=["unused"], values=[x + 100.])], n=6)
    z = np.ones(6)
    scaled = d * (x + 1.)
    with monkeypatch.context() as guard:
        def fail(*args, **kwargs):
            pytest.fail("A discarded interaction was expanded")

        guard.setattr(XtX.Design, "to_numpy", fail)
        simple = XtX.column_stack([scaled[:, [0]], z])
    assert simple.columns[0] == "x" and simple.p == 2
    columns = [3, 0, 3, 1]
    out = XtX.column_stack([scaled[:, columns], z])
    assert out._parent.p == 4  # x, two retained interaction columns, z
    ref = np.column_stack([np.asarray(scaled)[:, columns], z])
    np.testing.assert_array_equal(np.asarray(out), ref)
    np.testing.assert_array_equal(out.crossprod(), ref.T @ ref)


def test_weighted_group_fallback_preserves_cancellation_and_implicit_zeros(monkeypatch):
    from XtX import _plan

    d = XtX.from_blocks([dict(names=["x"], values=[[2.**54, 1., -2.**54]]),
                         dict(names=["b"], codes=[0, 1, 1], positions=[1])], n=3)
    monkeypatch.setattr(_plan, "primitive", lambda *args, **kwargs: None)
    for weights, expected in ((np.ones(3), [[1., 2.]]), ([np.inf, 1., 1.], [[np.inf, np.nan]])):
        result = XtX.design_statistic(d, "sum", by=[0, 0, 0], weights=weights)
        np.testing.assert_array_equal(result.values, expected)
