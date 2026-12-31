"""Golden instructions and operands for symbolic reductions."""
import numpy as np
import pytest

import XtX
from XtX import _core
from XtX._plan import KIND, TYPE


def test_normal_equations():
    def products(X, y):
        return dict(G=X.T @ X, r=X.T @ y)

    p = XtX.design_compile(products, coefficients=None, rows="y").program
    assert p.designs == (-1,) and p.inputs == (-2,)
    np.testing.assert_array_equal(p.ops, [[KIND["unit"], -1, -1], [KIND["input"], 0, -1]])
    np.testing.assert_array_equal(p.results, [[0, 0, 0, 0, 1, 0], [1, 0, -1, 1, 1, 0]])


def test_three_roots_share_projection():
    def objective(X, b, y):
        v = np.exp(X @ b)
        return dict(total=np.sum(v), score=X.T @ (v - y), gram=X.T @ (v[:, None] * X))

    p = XtX.design_compile(objective, fixed="y").program
    assert p.designs == (-1,) and p.inputs == (-2, -3)
    np.testing.assert_array_equal(p.ops, [[KIND["projection"], 0, 0], [KIND["exp"], 0, -1],
                                          [KIND["input"], 1, -1], [KIND["subtract"], 1, 2]])
    np.testing.assert_array_equal(p.results[:, 1:], [[-1, -1, 1, 1, 0], [0, -1, 3, 1, 0], [0, 0, 1, 2, 0]])


def test_rectangular_columns_keep_orientation():
    def mixed(X, Z, w):
        return dict(left=X.T @ (w[:, None] * Z), right=Z.T @ (w[:, None] * X))

    p = XtX.design_compile(mixed, designs=("X", "Z"), coefficients=None, rows="w").program
    assert p.designs == (-1, -2) and p.inputs == (-3,)
    np.testing.assert_array_equal(p.ops, [[KIND["input"], 0, -1]])
    np.testing.assert_array_equal(p.results[:, 1:], [[0, 1, 0, 2, 0], [1, 0, 0, 2, 0]])


def test_repeated_projection_with_another_coefficient():
    def difference(X, b, a):
        residual = X @ b - X @ a
        return dict(score=X.T @ residual, same=X.T @ (X @ b - X @ a))

    plan = XtX.design_compile(difference, coefficients=("b", "a"))
    assert plan.slots == {"score": 0, "same": 0}
    p = plan.program
    assert p.designs == (-1,) and p.inputs == (-2, -3)
    np.testing.assert_array_equal(p.ops, [[KIND["projection"], 0, 0], [KIND["projection"], 0, 1],
                                          [KIND["subtract"], 0, 1]])
    np.testing.assert_array_equal(p.results[:, 1:], [[0, -1, 2, 1, 0]])


def test_malformed_programs():
    d, v, s = TYPE["design"], TYPE["vector"], TYPE["scalar"]
    cross, total, product = KIND["cross"], KIND["sum"], KIND["product"]
    for graph, inputs in [
        ([], [d]), ([total], [d]), ([cross, -1], [d]), ([total, 0], [d]),
        ([total, 2**40], [d]), ([total, -2], [d]), ([total, -2], [d, s]),
        ([total, -2], [v, v]), ([total, -2], [d, 99]), ([cross, -1, -2], [d, s]),
        ([product, -1, -2], [d, v]), ([product, -1, -2, total, 0], [d, d]),
        ([cross, -1, -1, total, 0], [d]), ([cross, -1, -1, total], [d]),
    ]:
        with pytest.raises((ValueError, OverflowError)):
            _core.plan(graph, inputs)
