"""Helpers of the tests."""

import numpy as np
import pandas as pd
from formulaic import Formula, ModelSpec

import XtX


def to_polars(df: pd.DataFrame):
    """The data as a polars data frame, without pyarrow: pl.from_pandas() needs it for pandas' string columns."""
    import polars as pl

    cols = []
    for name, s in df.items():
        if isinstance(s.dtype, pd.CategoricalDtype):
            cols.append(pl.Series(name, s.astype(object).where(s.notna(), None).tolist(), dtype=pl.Categorical))
        elif isinstance(s.dtype, np.dtype) and s.dtype != object:
            cols.append(pl.Series(name, s.to_numpy(), nan_to_null=s.dtype.kind == "f"))
        else:  # strings
            cols.append(pl.Series(name, s.astype(object).where(s.notna(), None).tolist()))
    return pl.DataFrame(cols)


def moments(D, y, *, weights=None):
    """X'WX, X'Wy and y'Wy from design_products()."""
    names = ["xtx", "xty", "yty"] if weights is None else ["xtwx", "xtwy", "ytwy"]
    out = XtX.design_products(D, y=y, w=weights, outputs=names)
    return dict(zip(("xtx", "xty", "yty"), out.values()))


def design_matrix(formula, data, *, context=None, table=None, compress=None, **kw):
    """The design of the right-hand side of a formula, of a model spec, or of another design's formula on new data,
    from formulaic with XtX's materializer."""
    if hasattr(formula, "model_spec"):
        formula = formula.model_spec
    elif not isinstance(formula, ModelSpec):
        formula = Formula(formula)
        formula = getattr(formula, "rhs", formula)
    params = {k: v for k, v in (("table", table), ("compress", compress)) if v is not None}
    if params or not isinstance(formula, ModelSpec):
        kw["materializer_params"] = params
    return ModelSpec.from_spec(formula, output="XtX", materializer=XtX.FormulaicMaterializer, **kw).get_model_matrix(
        data, context=context)
