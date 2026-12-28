"""pyfixest's i() in a formula: the design is pyfixest's own matrix, computed
from the codes. A custom encoder that XtX does not know keeps formulaic's
dense matrix."""

import warnings

import formulaic
import numpy as np
import pandas as pd
import pytest
from formulaic.materializers.types import FactorValues

import XtX
from XtX._design import quadratic_diagonal


def make(n=600, seed=1):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({
        "x": rng.normal(size=n),
        "z": rng.normal(size=n),
        "year": rng.integers(2000, 2008, n),
        "k": rng.integers(0, 4, n),
        "s": rng.choice(["u", "v", "w"], n),
        "treat": rng.integers(0, 2, n).astype(bool),
    })
    d["g"] = pd.Categorical(rng.choice(list("abcd"), n), categories=list("dcbaz"))  # (z: unused)
    d["obool"] = d["treat"].astype(object)
    return d


def with_missing(d):
    """Missing values, and levels that only dropped rows have."""
    d = d.copy()
    d["year"] = d["year"].astype(float)
    d.loc[3, "year"], d.loc[3, "x"] = 1999, np.nan
    d.loc[4, "s"], d.loc[4, "z"] = "a", np.nan
    d.loc[5, "year"], d.loc[6, "x"], d.loc[7, "g"], d.loc[8, "s"] = np.nan, np.nan, np.nan, None
    return d


FORMULAS = [
    "i(year)",
    "i(year) + x",
    "x + i(year, ref=2003)",
    "0 + i(year) + i(s)",
    "i(g) + i(s) + z",
    "i(s, bin={'uv': ['u', 'v']}) + x",
    "i(year, x)",
    "i(year, x, ref=2003) + x + z",
    "i(year, treat, ref=2003)",
    "i(s, obool)",
    "i(year, k)",
    "i(year, C(k))",
    "i(year, C(k), ref=2003, ref2=1) + x",
    "i(g, s) + z",
    "0 + i(g, s)",
    "0 + i(g, s, ref2='u') + C(k)",
    "z:i(year)",
    "i(s):i(g) + x",
    "i(year, x):C(s)",
    "C(s):i(year, x, ref=2003)",
    "i(s) + i(s, x) + g*x",
]


@pytest.fixture
def context():
    pytest.importorskip("pyfixest")
    from pyfixest.estimation.formula import FORMULAIC_TRANSFORMS

    return dict(FORMULAIC_TRANSFORMS)


def check(D, M):
    X = M.to_numpy(dtype=np.float64)
    assert D._structure is not None
    assert list(D.columns) == list(M.columns)
    np.testing.assert_array_equal(np.asarray(D), X)
    np.testing.assert_array_equal(np.signbit(np.asarray(D)), np.signbit(X))  # (0 * -1 is -0.0)
    np.testing.assert_array_equal(D.to_sparse().toarray(), X)
    F = D.to_formulaic()
    np.testing.assert_array_equal(F.to_numpy(dtype=np.float64), X)
    assert D.structured
    rng = np.random.default_rng(2)
    b, w = rng.normal(size=D.p), rng.uniform(size=D.n)
    y, by = rng.normal(size=D.n), rng.integers(0, 5, D.n)
    np.testing.assert_allclose(D @ b, X @ b, atol=1e-10)
    np.testing.assert_allclose(D.T @ y, X.T @ y, atol=1e-10)
    np.testing.assert_allclose(D.crossprod(weights=w), X.T @ (w[:, None] * X), atol=1e-10)
    np.testing.assert_allclose(quadratic_diagonal(D, np.eye(D.p)), (X * X).sum(axis=1), atol=1e-10)
    np.testing.assert_allclose(XtX.design_statistic(D, by=by).to_numpy(),
                               pd.DataFrame(X).groupby(by).sum().to_numpy(), atol=1e-10)
    np.testing.assert_array_equal(np.asarray(D[10:50]), X[10:50])


@pytest.mark.parametrize("implicit", [True, False])
@pytest.mark.parametrize("data", [make(), with_missing(make())], ids=["complete", "missing"])
@pytest.mark.parametrize("formula", FORMULAS)
def test_matrix_and_products(formula, data, implicit, context, monkeypatch):
    monkeypatch.setattr("XtX._formulaic.IMPLICIT", implicit)
    M = formulaic.model_matrix(formula, data, context=context)
    check(XtX.design_matrix(formula, data, context=context), M)
    check(XtX.design_matrix(M.model_spec, data, context=context), M)


@pytest.mark.parametrize("formula", FORMULAS)
def test_new_data(formula, context):
    """Both ways: XtX's design and formulaic's spec keep the levels of the first data; unseen levels are zeros."""
    data = make()
    new = with_missing(make(80, seed=5))
    new = new[~new["year"].isin([2001, 2002])].reset_index(drop=True)
    new.loc[20, "year"], new.loc[21, "s"] = 2050, "new"
    D = XtX.design_matrix(formula, data, context=context)
    spec = formulaic.model_matrix(formula, data, context=context).model_spec
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        M = spec.get_model_matrix(new, context=context)
        check(XtX.design_matrix(D, new, context=context), M)
        check(XtX.design_matrix(spec, new, context=context), M)
        # the state XtX leaves in its spec serves formulaic too
        np.testing.assert_array_equal(
            D.model_spec.get_model_matrix(new, context=context).to_numpy(dtype=float), M.to_numpy(dtype=float))


def test_errors_are_those_of_i(context):
    for formula in ("i(s, bin={'q': ['nope']})", "i(year, x, ref2=1)"):
        with pytest.raises(Exception) as expected:
            formulaic.model_matrix(formula, make(), context=context)
        with pytest.raises(type(expected.value)) as actual:
            XtX.design_matrix(formula, make(), context=context)
        assert str(actual.value) == str(expected.value)


@pytest.mark.parametrize("two", [False, True])
def test_unknown_encoder_is_dense(two):
    def custom(f, x=None):
        def encoder(values, reduced_rank, drop_rows, encoder_state, model_spec):
            v = values.__wrapped__
            f, x = (v["__f__"], v["__x__"]) if two else (v, 1.0)
            encoder_state["seen"] = len(f)
            out = pd.DataFrame({"a": (f == "a") * x, "row": np.arange(len(f), dtype=float)})
            return FactorValues(out.drop(index=out.index[drop_rows]), kind="numerical", column_names=("a", "row"))

        return FactorValues({"__f__": f, "__x__": x} if two else f, kind="categorical", encoder=encoder)

    d = make()
    formula = "x + custom(g, z)" if two else "x + custom(g)"
    M = formulaic.model_matrix(formula, d, context={"custom": custom})
    D = XtX.design_matrix(formula, d, context={"custom": custom})
    np.testing.assert_array_equal(np.asarray(D), M.to_numpy(dtype=float))
    assert list(D.columns) == list(M.columns)
    assert D.model_spec.encoder_state["custom(g, z)" if two else "custom(g)"][1] == {"seen": len(d)}
