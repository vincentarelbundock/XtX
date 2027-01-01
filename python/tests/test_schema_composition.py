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
    with pytest.raises(ValueError, match="without a group"):
        XtX.from_blocks([dict(names=["one"], codes=unmatched)], n=4)


@pytest.mark.parametrize("block", [
    dict(codes=[0, 2], encoding=[[1.], [2.]]),
    dict(codes=[1, 0], encoding=[[1.], [2.]], positions=[0]),
    dict(codes=[1, 0], encoding=[[1., 2.], [3., 4.]]),
    dict(encoding=[[1.], [2.]]),
])
def test_invalid_encoding(block):
    with pytest.raises(ValueError, match="encoding"):
        XtX.from_blocks([dict(names=["a"], **block)], n=2)
