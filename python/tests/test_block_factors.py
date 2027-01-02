import numpy as np
import pytest

import XtX


def test_factor_components_with_selection():
    f = np.array([0, 1, 2, 3, 0, 1, -1])
    g = np.array([0, 1, 1, 0, 1, 0, -1])
    x = np.arange(1., 8.)
    z = x - 3
    E = np.array([[2., 0.], [-1., 3.]])
    axes = [dict(codes=f, map=[1, 0, 0, -1]), dict(codes=g, encoding=E)]
    D = XtX.from_blocks([
        dict(names=["first"], codes=f),
        dict(names=list("abcdefgh"), values=[x, z], factors=axes),
    ], valid=f >= 0)
    assert D.columns == ["first", *"abcdefgh"]
    main, product = D._structure.terms
    assert main.components[0].codes is product.components[1].codes
    np.testing.assert_array_equal(product.components[1].cmap, [1, 0, 0, -1])
    B = np.column_stack([v * a for a in ((f == 1) | (f == 2), f == 0) for v in (x, z)])
    M = np.column_stack([f == 0, B * E[g, :1], B * E[g, 1:]])[:6]
    np.testing.assert_array_equal(np.asarray(D), M)
    w = np.array([-3., 2., 0., 1., -1., 4.])
    np.testing.assert_array_equal(D.crossprod(weights=w), M.T @ (M * w[:, None]))
    j = [8, 0, 3, 3]
    np.testing.assert_array_equal(np.asarray(D[:, j]), M[:, j])


def test_crossed_indicator_slopes():
    i = np.tile([0, 1], 4)
    h = np.tile([0, 0, 1, 1], 2)
    v = np.repeat([-1., 1.], 4)
    both = [dict(codes=i, positions=[0, 1]), dict(codes=h, positions=[0, 1])]
    X = XtX.from_blocks([dict(names=list("abcd"), factors=both),
                         dict(names=list("efgh"), factors=both, values=[v])], n=8)
    assert XtX.qr(X).rank == 8
    np.testing.assert_array_equal(X.crossprod(), 2 * np.eye(8))
    with pytest.raises(ValueError, match="width"):
        XtX.from_blocks([dict(names=["a"], factors=both)], n=8)
    with pytest.raises(ValueError, match="map"):
        XtX.from_blocks([dict(names=["a"], factors=[dict(codes=i, map=[-2, 0])])], n=8)
    with pytest.raises(ValueError, match="factors"):
        XtX.from_blocks([dict(names=["a"], codes=i, factors=both)], n=8)


def test_two_roles_of_one_partition():
    f = np.array([0, 1, 2])
    axes = [dict(codes=f, map=[0, 0, 1]), dict(codes=f, map=[0, 1, 1])]
    X = XtX.from_blocks([dict(names=list("abcd"), factors=axes)], n=3)
    a, b = X._structure.terms[0].components
    assert a.var != b.var and a.codes is b.codes
    M = np.eye(4)[[0, 2, 3]]
    np.testing.assert_array_equal(np.asarray(X), M)
    np.testing.assert_array_equal(X.crossprod(), M.T @ M)
    stacked = XtX.column_stack([X, X])
    np.testing.assert_array_equal(stacked.crossprod(), np.tile(M.T @ M, (2, 2)))
