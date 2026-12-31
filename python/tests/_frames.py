"""Helpers of the tests."""

import numpy as np
import pandas as pd
import pytest
from formulaic import Formula, ModelSpec

import XtX


class _DuckDB:
    """The module duckdb. Without it, a test that uses it is skipped, and the others of its file run."""

    def __getattr__(self, name):
        if name.startswith("_"):  # (pytest looks for its marks on every name of a module)
            raise AttributeError(name)
        return getattr(pytest.importorskip("duckdb"), name)


duckdb = _DuckDB()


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
    """Compute X'WX, X'Wy and y'Wy together for a single response."""
    with XtX.design_fuse() as out:
        if isinstance(y, str):
            y = D.column(y)
        elif not isinstance(y, XtX.RemoteColumn):
            y = np.asarray(y)
        if isinstance(weights, str):
            weights = D.column(weights)
        elif weights is not None and not isinstance(weights, XtX.RemoteColumn):
            weights = out.input(np.asarray(weights))
        wy = y if weights is None else weights * y
        out.output(xtx=D.crossprod() if weights is None else D.T @ (weights[:, None] * D), xty=D.T @ wy, yty=y.T @ wy)
    return out


def design_matrix(formula, data, *, context=None, table=None, **kw):
    """The design of the right-hand side of a formula, of a model spec, or of another design's formula on new data,
    from formulaic with XtX's materializer."""
    if hasattr(formula, "model_spec"):
        formula = formula.model_spec
    elif not isinstance(formula, ModelSpec):
        formula = Formula(formula)
        formula = getattr(formula, "rhs", formula)
    params = {k: v for k, v in (("table", table),) if v is not None}
    if params or not isinstance(formula, ModelSpec):
        kw["materializer_params"] = params
    return ModelSpec.from_spec(formula, output="XtX", materializer=XtX.FormulaicMaterializer, **kw).get_model_matrix(
        data, context=context)
