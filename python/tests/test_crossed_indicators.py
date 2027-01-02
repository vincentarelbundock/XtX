"""A crossed indicator selects one column in formula order, or none."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal

import XtX

pd = pytest.importorskip("pandas")
model_matrix = pytest.importorskip("formulaic").model_matrix


def _moments(X, b, w):
    return dict(score=X.T @ (X @ b), gram=X.T @ (w[:, None] * X))


@pytest.mark.parametrize("formula", [
    "~ 0 + f:g + f:g:x + f:h",  # same first factor, different second axis
    "~ x * f * g",                # omitted levels on both axes
    "~ 0 + h:f:g + h:f:x:g",     # slope between factors
    "~ x * C(f, contr.sum) * g",  # general reader
])
def test_crossed_indicators(formula):
    i = np.arange(257)
    d = pd.DataFrame(dict(f=pd.Categorical(i % 3), g=pd.Categorical((i % 7) % 3),
                          h=pd.Categorical((i % 3 + i % 2) % 3), x=i % 5 - 2.))
    # An empty pair, without dropping either level.
    d.loc[(d.f == 2) & (d.g == 1), "g"] = 0
    X = model_matrix(formula, d, materializer=XtX.FormulaicMaterializer).__wrapped__
    A = np.asarray(model_matrix(formula, d), dtype=float)
    b, w = np.arange(X.p, dtype=float) - 4, i % 9 - 4.
    ref = _moments(A, b, w)
    assert_array_equal(X @ b, A @ b)
    assert_array_equal(X.crossprod(weights=w), ref["gram"])
    assert_array_equal(XtX.gram_diagonal(X, weights=w), np.diag(ref["gram"]))
    step = XtX.design_compile(_moments, designs=("X",), rows=("w",)).bind({"X": X})
    result = step(b=b, w=w)
    for key in ref:
        assert_array_equal(result[key], ref[key])
    assert_array_equal(step(b=b, w=w, outputs="score")["score"], ref["score"])
    by = i % 2
    assert_array_equal(X.crossprod(weights=w, by=by),
                       np.stack([_moments(A[by == g], b, w[by == g])["gram"] for g in (0, 1)]))
    w[0] = np.inf
    with np.errstate(invalid="ignore"):
        assert_array_equal(X.T @ w, A.T @ w)


def test_large_level_grid_with_small_output():
    # 50,000² levels exceed int32. The two indicator maps still select
    # only two columns, and need no table indexed by the joint level.
    a = np.full(50_000, -1, dtype=np.int32)
    a[[0, -1]] = [1, 0]
    f, g = [0, 49999, 2, 0], [49999, 49999, 49999, 2]
    X = XtX.from_blocks([dict(names=["a", "b"], factors=[
        dict(codes=f, map=a), dict(codes=g, map=np.minimum(a, 0))
    ])], n=4)
    A = np.array([[0., 1.], [1., 0.], [0., 0.], [0., 0.]])
    w = np.arange(1., 5.)
    assert_array_equal(np.asarray(X), A)
    assert_array_equal(X @ w[:2], A @ w[:2])
    assert_array_equal(X.T @ w, A.T @ w)
    assert_array_equal(X.crossprod(weights=w), A.T @ (w[:, None] * A))
    assert_array_equal(XtX.gram_diagonal(X, weights=w), w[[1, 0]])
