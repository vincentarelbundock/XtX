"""Series and data frames of other libraries (polars, pyarrow, narwhals) as
pandas objects.

polars' own ``to_pandas()`` needs pyarrow, which polars does not require.
Without pyarrow, the columns are converted one at a time, to the types
``to_pandas()`` gives: a categorical or an enum to a pandas categorical with
the same categories (an enum's ordered), a date to datetime64[ms], any
other type through numpy.
"""

from __future__ import annotations

from typing import Any

import pandas as pd  # (this module is only imported for formulas)


def to_pandas(x: Any) -> Any:
    """x (a series or a data frame with a ``to_pandas()`` method) as pandas."""
    try:
        return x.to_pandas()
    except ImportError:  # polars without pyarrow
        return _convert(x)


def _convert(x: Any) -> Any:
    import narwhals as nw

    obj = nw.from_native(nw.to_native(x, pass_through=True), eager_only=True, allow_series=True)
    if isinstance(obj, nw.Series):
        return _series(obj)
    return pd.DataFrame({c: _series(obj.get_column(c)) for c in obj.columns})


def _series(s: Any) -> pd.Series:
    import narwhals as nw

    dt = s.dtype
    if isinstance(dt, nw.Enum):  # all the categories, also those absent from the data
        return pd.Series(pd.Categorical(s.to_list(), categories=list(dt.categories), ordered=True), name=s.name)
    if isinstance(dt, nw.Categorical):  # the categories that occur, in order (as to_pandas() gives them)
        cats = s.drop_nulls().unique(maintain_order=True).to_list()
        return pd.Series(pd.Categorical(s.to_list(), categories=cats), name=s.name)
    if isinstance(dt, nw.Date):  # to_pandas() gives datetime64[ms]
        s = s.cast(nw.Datetime("ms"))
    return pd.Series(s.to_numpy(), name=s.name)
