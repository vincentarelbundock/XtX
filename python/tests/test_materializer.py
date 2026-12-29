"""XtX designs from formulaic's own functions (XtX.FormulaicMaterializer)."""

import copy
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from formulaic import Formula, model_matrix
from formulaic.errors import FormulaMaterializationError, FormulaMaterializerNotFoundError
from formulaic.materializers import FormulaMaterializer

import XtX

FORMULAS = ["x * f + g", "0 + f:x", "C(f, contr.sum) * z", "C(f, contr.poly) + C(g, contr.SAS)",
            "poly(z, 3) + scale(z):g",
            "bs(z, df=4) * f", "1", "np.log(z ** 2) + f:g", "z + 2:f"]


def make(n=200):
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"y": rng.normal(size=n), "x": rng.normal(size=n), "z": rng.normal(size=n),
                      "f": rng.choice(list("abc"), n), "g": rng.choice(list("uv"), n)})
    d.index = np.arange(n) * 10
    return d


def with_missing(d):
    d = d.copy()
    d.loc[d.index[[3, 9]], "x"] = np.nan
    return d


def xtx(formula, data, **kw):
    return model_matrix(formula, data, materializer=XtX.FormulaicMaterializer, **kw)


def same(m, ref):
    assert isinstance(m, XtX.Design) and type(m.__wrapped__) is XtX.Design
    np.testing.assert_array_equal(np.asarray(m), np.asarray(ref.to_numpy(), dtype=np.float64))
    assert m.columns == list(ref.columns) == list(m.model_spec.column_names)


@pytest.mark.parametrize("formula", FORMULAS)
@pytest.mark.parametrize("kind", ["pandas", "polars"])
def test_model_matrix(formula, kind):
    data = make()
    if kind == "polars":
        from _frames import to_polars

        pytest.importorskip("polars")
        pytest.importorskip("pyarrow")  # formulaic's own matrix, the reference, needs it for polars factors
        data = to_polars(data)
    else:
        data = with_missing(data)
    m, ref = xtx(formula, data), model_matrix(formula, data)
    same(m, ref)
    D = XtX.design_matrix(formula, data)
    assert D.columns == m.columns and np.array_equal(np.asarray(D), np.asarray(m))
    # the spec of the result gives designs, that of the design formulaic's own matrices
    new = data[:7]
    same(m.model_spec.get_model_matrix(new), ref.model_spec.get_model_matrix(new))
    assert type(D.model_spec.get_model_matrix(new)).__name__ == "ModelMatrix"
    assert not isinstance(D.model_spec.get_model_matrix(new), XtX.Design)


def test_response_and_operations():
    d = with_missing(make())
    m, ref = xtx("y ~ x * f", d), model_matrix("y ~ x * f", d)
    same(m.rhs, ref.rhs)
    same(m.lhs, ref.lhs)
    assert m.rhs.index.equals(ref.rhs.index)
    X, y = ref.rhs.to_numpy(dtype=float), ref.lhs.to_numpy(dtype=float)[:, 0]
    np.testing.assert_allclose(m.rhs.crossprod(), X.T @ X, atol=1e-10)
    np.testing.assert_allclose(m.rhs.T @ y, X.T @ y, atol=1e-10)
    np.testing.assert_allclose(m.rhs @ np.ones(X.shape[1]), X.sum(1), atol=1e-10)
    np.testing.assert_allclose(XtX.design_statistic(m.rhs), X.sum(0), atol=1e-10)
    xb = XtX.design_products(m.rhs, np.ones(X.shape[1]), outputs="xb")["xb"]
    np.testing.assert_allclose(xb, X.sum(1), atol=1e-10)
    assert XtX.qr(m.rhs).rank == X.shape[1]
    same(xtx(m.rhs.model_spec, d), ref.rhs)
    np.testing.assert_array_equal(np.asarray(XtX.design_matrix(m.model_spec, d)), X)


def test_other_ways_to_ask():
    d = make()
    same(Formula("x + f").get_model_matrix(d, materializer=XtX.FormulaicMaterializer), model_matrix("x + f", d))
    assert type(model_matrix("x", d).__wrapped__) is pd.DataFrame  # the default is unchanged
    with pytest.raises(FormulaMaterializationError):
        xtx("x", d, output="numpy")
    with pytest.raises(NotImplementedError, match="several parts"):
        XtX.design_matrix("y ~ x | z", d)
    with pytest.raises(AttributeError):
        XtX.nothing


def test_copies():
    def double(v):  # a local function, which the design finds again for new columns
        return 2 * v

    unused = (i for i in range(3))  # (cannot be pickled)
    m = model_matrix("x * f + double(z)", make(), materializer=XtX.FormulaicMaterializer)
    assert set(m._src[3]) == {"double"} and unused
    np.testing.assert_array_equal(m.column("double(x)"), 2 * make().x)
    m = xtx("x * f", make())
    for c in (copy.copy(m), copy.deepcopy(m), pickle.loads(pickle.dumps(m))):
        assert np.array_equal(np.asarray(c), np.asarray(m)) and c.model_spec.materializer == "XtX"


def test_formulaic_is_unchanged():
    """formulaic never chooses XtX's materializer: other packages get what they would without it."""
    cls = XtX.FormulaicMaterializer
    d = make()
    for data in (d, d.to_dict("list"), d.to_records(index=False), np.asarray(d), None):
        assert not cls.SUPPORTS_INPUT(data)
        for output in (None, "pandas", "numpy", "sparse", "XtX", "other"):
            try:
                chosen = FormulaMaterializer.for_data(data, output=output)
            except FormulaMaterializerNotFoundError:
                continue
            assert not issubclass(chosen, cls)
    assert not any(issubclass(c, cls) for cs in FormulaMaterializer.REGISTERED_INPUTS.values() for c in cs)
    assert [c for c in FormulaMaterializer.REGISTERED_NAMES.values() if issubclass(c, cls)] == [cls]


def test_import_is_lazy():
    code = ("import sys, XtX; assert 'formulaic' not in sys.modules; XtX.FormulaicMaterializer; "
            "assert 'formulaic' in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)
