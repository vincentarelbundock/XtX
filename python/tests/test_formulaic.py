"""Formulas: all of formulaic's syntax gives formulaic's matrix, from one evaluation of each factor, and what is not
described by a structure is formulaic's dense matrix."""

import formulaic
import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix
from formulaic import model_matrix
from formulaic.errors import FactorEncodingError
from formulaic.materializers.types import FactorValues

import XtX

COMPACT = ["x * f * g", "(x + z + f) ** 2", "f / x", "x %in% f", "f - 1", "b * f", "C(k)", "C(f, contr.treatment('b'))",
           "C(f, contr.SAS)", "C(f, contr.sum)", "C(f, contr.helmert)", "C(f, contr.diff)", "C(f, contr.poly)",
           "C(f, {'p': [1, 0, -1]})", "C(f, levels=['c', 'b', 'a'])", "C(f, spans_intercept=False)", "poly(x, 3) * f",
           "bs(x, df=5) * f", "cr(x, df=4)", "cc(x, df=4)", "cs(x, df=4)", "scale(x)", "center(x):f", "standardize(x)",
           "lag(x)", "log(z)", "np.log(z)", "I(x ** 2)", "{x + z}:f", "`x`", "Q('x')", "1", "0 + x"]
DENSE = ["hashed(f, levels=5)", "x + 2:f", "3:x", "2:x:f"]


def make(n=300):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"x": rng.normal(size=n), "z": rng.uniform(1, 2, n), "b": rng.random(n) > .5,
                         "f": rng.choice(list("abc"), n), "g": pd.Categorical(rng.choice(list("uv"), n)),
                         "k": rng.integers(0, 4, n)})


@pytest.mark.parametrize("formula", COMPACT + DENSE)
def test_syntax_of_formulaic(formula):
    d = make()
    D, M = design_matrix(formula, d), formulaic.model_matrix(formula, d)
    np.testing.assert_array_equal(np.asarray(D), M.to_numpy(dtype=np.float64))
    assert list(D.columns) == list(M.columns)
    assert (D._structure is not None) == (formula in COMPACT)


@pytest.mark.parametrize("formula", ["x + once(z)", "x + 2:once(z)"])  # (compact, dense)
def test_factors_are_evaluated_once(formula):
    calls = []
    design_matrix(formula, make(), context={"once": lambda v: calls.append(1) or v})
    assert calls == [1]


def test_several_parts():
    d = make()
    m, ref = (formulaic.model_matrix("x ~ z | f", d, **kw) for kw in ({"materializer": XtX.FormulaicMaterializer}, {}))
    for D, M in ((m.lhs, ref.lhs), (m.rhs[0], ref.rhs[0]), (m.rhs[1], ref.rhs[1])):
        np.testing.assert_array_equal(np.asarray(D), M.to_numpy(dtype=np.float64))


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
    formula = "x + custom(f, z)" if two else "x + custom(f)"
    M = formulaic.model_matrix(formula, d, context={"custom": custom})
    D = design_matrix(formula, d, context={"custom": custom})
    np.testing.assert_array_equal(np.asarray(D), M.to_numpy(dtype=float))
    assert list(D.columns) == list(M.columns)
    assert D.model_spec.encoder_state["custom(f, z)" if two else "custom(f)"][1] == {"seen": len(d)}


@pytest.mark.parametrize("formula", ["~ year + x", "~ year:x", "~ 0 + year"])
def test_categorical_became_number(formula):
    """The numbers of a categorical must not fill the columns of its indicators."""
    d = pd.DataFrame({"year": pd.Categorical([2019, 2020, 2021, 2019]), "x": [1., 2., 3., 5.]})
    new = d.assign(year=d["year"].astype("int64"))
    D = model_matrix(formula, d, materializer=XtX.FormulaicMaterializer)
    with pytest.raises(FactorEncodingError, match="`year` was categorical"):
        D.model_spec.get_model_matrix(new)
    batches = XtX.from_batches(D, lambda i: new[2 * i:2 * i + 2], n_chunks=2)
    with pytest.raises(FactorEncodingError, match="`year` was categorical"):
        XtX.design_reduce(batches, lambda X: X.crossprod())
    np.testing.assert_array_equal(np.asarray(D.model_spec.get_model_matrix(d)), np.asarray(D))
