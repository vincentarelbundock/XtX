"""Test data as polars data frames, without pyarrow: pl.from_pandas() needs
pyarrow for pandas' string columns, which polars itself does not require."""

import numpy as np
import pandas as pd


def to_polars(df: pd.DataFrame):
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
