"""A numeric panel can emit the prediction it uses in several reductions."""
import numpy as np
import pytest

import XtX

LABEL = "tiled row expressions"


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("structured", [True, False])
@pytest.mark.parametrize("column", [True, False])
def test_shared_panel(threads, structured, column):
    rng = np.random.default_rng(172)
    n = 70003
    x = rng.normal(size=n)
    i = rng.integers(0, 7, size=n)
    if structured:
        from _frames import design_matrix
        import pandas as pd

        d = design_matrix("~ x*i", pd.DataFrame(dict(x=x, i=i)))
        X = np.asarray(d)
    else:
        X = np.column_stack((np.ones(n), x, i, x*i)).copy(order="F")
        d = XtX.from_array(X)
    y = rng.normal(size=n)
    b = rng.normal(size=X.shape[1])
    w = rng.normal(size=n)[::-1]
    if column:
        b, y = b[:, None], y[:, None]
    old = XtX.options(threads=threads)
    try:
        with XtX.design_fuse() as out:
            fit = d @ b
            e = y - fit
            z = dict(fit=fit, score=d.T @ (e * (w[:, None] if column else w)), loss=np.sum(e*e),
                     diag=XtX._diagonals.gram_diagonal(d, weights=w), cols=d.sum(axis=0), second=d.T @ y)
            assert LABEL in out.explain(z, analyze=True)["optimizations"]
            out.output(**z)
    finally:
        XtX.options(**old)
    e = y - X @ b
    expected = dict(fit=X @ b, score=X.T @ (e * (w[:, None] if column else w)), loss=np.sum(e*e),
                    diag=(X*X).T @ w, cols=X.sum(axis=0), second=X.T @ y)
    for k, v in expected.items():
        assert np.shape(out[k]) == np.shape(v)
        np.testing.assert_allclose(out[k], v, atol=1e-8, rtol=1e-11)


@pytest.mark.parametrize("scale", [1., 1e150])
def test_panel_no_expressions_or_declined(scale):
    X = np.asfortranarray(np.arange(202.).reshape(101, 2)*scale)
    d = XtX.from_array(X)
    with XtX.design_fuse() as out:
        z = dict(a=d.sum(), b=XtX._diagonals.gram_diagonal(d))
        assert (LABEL in out.explain(z, analyze=True)["optimizations"]) == (scale == 1.)
        out.output(**z)
    np.testing.assert_allclose(out["a"], X.sum(axis=0))
    np.testing.assert_allclose(out["b"], (X*X).sum(axis=0))


def test_panel_preserves_host_expressions_and_repeated_outputs():
    X = np.asfortranarray(np.arange(66.).reshape(33, 2))
    d = XtX.from_array(X)
    b = np.array([2., -1.])
    y = np.arange(33, dtype=np.int16)*100
    with XtX.design_fuse() as out:
        fit = d @ b
        e = y - fit
        out.output(score=d.T @ e, err=e, squared=d.T @ (y*y), fit=fit, other=d @ (-b))
    np.testing.assert_allclose(out["score"], X.T @ (y-X @ b))
    np.testing.assert_allclose(out["err"], y-X @ b)
    np.testing.assert_allclose(out["squared"], X.T @ (y*y))
    np.testing.assert_allclose(out["fit"], X @ b)
    np.testing.assert_allclose(out["other"], -(X @ b))


def test_panel_retries_nonfinite_response():
    X = np.asfortranarray(np.arange(66.).reshape(33, 2))
    d = XtX.from_array(X)
    y = np.arange(33.)
    y[-1] = np.nan
    with XtX.design_fuse() as out:
        z = dict(a=d.sum(), b=d.T @ y)
        assert LABEL in out.explain(z, details=True)["optimizations"]
        assert LABEL not in out.explain(z, analyze=True)["optimizations"]
        out.output(**z)
    np.testing.assert_allclose(out["a"], X.sum(axis=0))
    np.testing.assert_allclose(out["b"], X.T @ y)


def test_missing_derived_response_does_not_discard_other_results():
    X = np.asfortranarray(np.arange(66.).reshape(33, 2))
    d = XtX.from_array(X)
    y, b = np.arange(33.), np.ones(2)
    y[-1] = np.nan
    with XtX.design_fuse() as f:
        z = [d.T @ (y - d @ b), d.sum(), XtX._diagonals.gram_diagonal(d, weights=np.ones(len(y)))]
        assert "panel" in dict(f._plan(f._state(z))[1])
        got = f.compute(z)
    for a, expected in zip(got, [X.T @ (y - X @ b), X.sum(0), (X*X).sum(0)]):
        np.testing.assert_allclose(a, expected)


@pytest.mark.parametrize("scale", [1., 1e102])
def test_shared_multiplier_retains_product_bounds(scale):
    X = np.asfortranarray(np.arange(202.).reshape(101, 2)/10)
    d = XtX.from_array(X)
    y, b = np.arange(len(X))*scale, np.ones(2)
    with XtX.design_fuse() as f:
        e = y - d @ b
        # Multiplying by zero can hide a large finite value. Both
        # reductions still require product bounds on their shared input.
        z = [d.T @ e, XtX._diagonals.gram_diagonal(d, weights=e), d.sum(), np.sum(e*0.)]
        assert LABEL in f.explain(z, details=True)["optimizations"]
        assert (LABEL in f.explain(z, analyze=True)["optimizations"]) == (scale == 1.)
        got = f.compute(z)
    e = y - X @ b
    for a, expected in zip(got, [X.T @ e, (X*X).T @ e, X.sum(0), 0.]):
        np.testing.assert_allclose(a, expected)
