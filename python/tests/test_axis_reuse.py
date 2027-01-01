"""Full and reduced indicator products against explicit membership tests."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal as same

import XtX


@pytest.fixture(autouse=True, params=[1, 4])
def threads(request):
    old = XtX.options(threads=request.param)
    try:
        yield
    finally:
        XtX.options(**old)


def _products(X, Z, w):
    return dict(gram=X.T @ (w[:, None] * X), mixed=X.T @ (w[:, None] * Z),
                reverse=Z.T @ (w[:, None] * X), score=X.T @ w)


def _design(x, *terms):
    blocks = [dict(names=["one"]), dict(names=["x"], values=[x])]
    dense = [np.ones(len(x)), x]
    for j, (groups, labels, levels) in enumerate(terms):
        names = [f"f{j}_{k}" for k in levels]
        if np.all(np.diff(levels) > 0):
            encoding = dict(positions=levels)
        else:
            encoding = dict(encoding=np.eye(groups.G)[:, levels])
        blocks.append(dict(names=names, codes=groups, **encoding))
        blocks.append(dict(names=["x:" + k for k in names], codes=groups, values=[x], **encoding))
        indicators = labels[:, None] == levels
        dense.extend((indicators, x[:, None] * indicators))
    return XtX.from_blocks(blocks, n=len(x)), np.column_stack(dense)


def test_rebind_level_orders_and_membership():
    # A single Groups object keeps membership identical across terms and
    # designs. The other partition has the same domain and different rows.
    i = np.arange(2309)
    x, w = i % 13 - 6., i % 17 - 8.
    f, h = i % 8, (i // 8) % 8
    g, other = (XtX.design_groups(x[:, None], key) for key in (f, h))
    full = np.arange(8)
    reduced = full[1:]
    X, A = _design(x, (g, f, full), (g, f, reduced))
    plan = XtX.design_compile(_products, designs=("X", "Z"), rows="w", coefficients=None)
    first = None
    # Keep the same widths. Change the omitted level, column order or
    # partition, then reuse the first binding with new weights.
    for term in ((g, f, reduced), (g, f, np.delete(full, 3)),
                 (g, f, reduced[::-1]), (g, f, np.roll(reduced, 2)), (other, h, reduced)):
        Z, B = _design(x, term)
        step = plan.bind(dict(X=X, Z=Z))
        expected = _products(A, B, w)  # all products and sums are small integers
        if first is None:
            first = step, expected["mixed"]
        for result in (_products(X, Z, w), step(w=w)):
            for name, ref in expected.items():
                same(result[name], ref)
        same(step(w=w, outputs="mixed")["mixed"], expected["mixed"])
    step, ref = first
    same(step(w=-w)["mixed"], -ref)


def test_signed_weights_keep_reference_and_nonreference_residuals():
    # The outer copies cancel exactly, leaving only the middle copy.
    # Use the reduced encoding first, then the full one on the same rows.
    full = np.arange(8)
    f = np.tile(full, 3)
    x = np.tile(full - 2., 3)
    g = XtX.design_groups(x[:, None], f)
    X, A = _design(x, (g, f, full[1:]), (g, f, full))
    Z, B = _design(x, (g, f, full))
    large = np.full(len(full), 2.**60)
    w = np.concatenate((large, full * 2. - 7., -large))
    middle = np.arange(8, 16)
    plan = XtX.design_compile(_products, designs=("X", "Z"), rows="w", coefficients=None)
    expected = _products(A[middle], B[middle], w[middle])
    for result in (_products(X, Z, w), plan.bind(dict(X=X, Z=Z))(w=w)):
        for name, ref in expected.items():
            same(result[name], ref)

    key = f % 2
    groups = XtX.design_groups(x[:, None], key, levels={"id": [1, 2, 0]})
    result = plan.bind(dict(X=X, Z=Z), by=groups)(w=w)
    same(result["keys"], [1, 2, 0])
    for j, label in enumerate([1, 2, 0]):
        rows = middle[key[middle] == label]
        for name, ref in _products(A[rows], B[rows], w[rows]).items():
            same(result[name][j], ref)
    same(X.crossprod(w[:, None] * Z, by=groups), result["mixed"])
