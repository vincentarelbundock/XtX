"""Formulas: all of formulaic's syntax gives formulaic's matrix, from one evaluation of each factor, and what is not
described by a structure is formulaic's dense matrix."""

import formulaic
import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix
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
