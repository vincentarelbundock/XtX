"""Random formulas compared with formulaic, ignoring only NaN representations.

The formulas combine numeric, integer, boolean, string and categorical
variables (with an unused category), contrasts and stateful transforms,
in interactions of up to three factors; half the data sets have NaN, +-Inf,
-0.0 and values near the limits of a double. Each case checks the dense
matrix, its column names, to_formulaic()'s dtypes and index, and new data
(with missing values), or that both packages raise. New data with new levels
are an error of XtX alone: formulaic warns, and encodes them as zeros.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from _frames import design_matrix
from formulaic import model_matrix
from formulaic.errors import DataMismatchWarning

ATOMS = ["x1", "x2", "x3", "k", "b", "s", "c", "C(s, contr.sum)", "C(c, contr.helmert)", "C(k)",
         "poly(x3, 2)", "center(x2)", "I(x1 * 2)", "scale(x3)", "bs(x3, df=3)", "np.exp(x2)",
         "C(s, contr.poly)"]
CASES = 300


def bits(a):
    values = np.array(a, dtype=np.float64, order="C", copy=True)
    values[np.isnan(values)] = np.nan
    return values.view(np.uint64)


def test_dense_equality_normalizes_only_nans():
    payloads = np.array([0x7FF8000000000001, 0xFFF800000000002A], dtype=np.uint64)
    original = payloads.copy()
    values = payloads.view(np.float64)
    values.flags.writeable = False
    normalized = bits(values)
    assert normalized[0] == normalized[1]
    assert np.isnan(normalized.view(np.float64)).all()
    np.testing.assert_array_equal(payloads, original)

    others = np.array([0.0, -0.0, np.inf, -np.inf, np.finfo(np.float64).smallest_subnormal])
    np.testing.assert_array_equal(bits(others), others.view(np.uint64))
    assert not np.array_equal(bits([0.0]), bits([-0.0]))


def random_data(rng, n, special):
    def num():
        v = rng.normal(size=n) * 10.0 ** rng.integers(-3, 4)
        if special:
            m = rng.random(n)
            v[m < 0.02] = np.nan
            v[(m >= 0.02) & (m < 0.03)] = np.inf
            v[(m >= 0.03) & (m < 0.04)] = -np.inf
            v[(m >= 0.04) & (m < 0.08)] = -0.0
            v[(m >= 0.08) & (m < 0.09)] = 1e200
        return v

    levels = list("pqrstu")[: rng.integers(2, 7)]
    s = rng.choice(levels, n).astype(object)
    if special and rng.random() < 0.5:
        s[rng.random(n) < 0.03] = None
    c = pd.Categorical(rng.choice(list("ABCD"), n), categories=list("ABCDE"))
    return pd.DataFrame({"x1": num(), "x2": num(), "x3": rng.uniform(size=n),
                         "k": rng.integers(1, 5, n), "b": rng.random(n) < 0.5, "s": s, "c": c})


def random_formula(rng):
    terms = [":".join(rng.choice(ATOMS, rng.integers(1, 4), replace=False))
             for _ in range(rng.integers(1, 5))]
    f = " + ".join(terms)
    return "0 + " + f if rng.random() < 0.25 else f


def outcome(f):
    try:
        return f(), None
    except Exception as e:  # the type of error, to compare
        return None, type(e).__name__


@pytest.mark.parametrize("seed", range(CASES))
def test_random_formula_identical_to_formulaic(seed):
    rng = np.random.default_rng(seed)
    special = seed % 2 == 1
    d = random_data(rng, int(rng.integers(30, 400)), special)
    new = random_data(rng, 20, special)
    f = random_formula(rng)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mm, ref_err = outcome(lambda: model_matrix(f, d))
        D, err = outcome(lambda: design_matrix(f, d))
        assert (ref_err is None) == (err is None), (f, ref_err, err)
        if ref_err is not None:
            return
        assert D.columns == list(mm.columns) == list(D.model_spec.column_names), f
        assert np.array_equal(bits(np.asarray(D)), bits(mm.to_numpy(dtype=np.float64))), f
        F = D.to_formulaic()
        assert list(F.columns) == D.columns, f
        # products involving a numeric factor are float64 (XtX computes them so)
        prods = {nm for t in (D._structure.terms if D._structure is not None else ())
                 if len(t.components) > 1 and any(c.kind == "n" for c in t.components) for nm in t.names}
        assert list(F.dtypes) == [np.dtype(np.float64) if nm in prods else dt for nm, dt in mm.dtypes.items()], f
        assert F.index.equals(mm.index), f
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            outcome(lambda: mm.model_spec.get_model_matrix(new))
        if any(issubclass(w.category, DataMismatchWarning) for w in caught):
            assert outcome(lambda: design_matrix(D, new))[1] == "FactorEncodingError", f
            new = new[new.s.isin(d.s) & new.k.isin(d.k) & new.c.isin(d.c)]
        ref_new, ref_err = outcome(lambda: mm.model_spec.get_model_matrix(new).to_numpy(dtype=np.float64))
        got_new, err = outcome(lambda: np.asarray(design_matrix(D, new)))
        assert (ref_err is None) == (err is None), (f, ref_err, err)
        if ref_err is None:
            assert np.array_equal(bits(got_new), bits(ref_new)), f
