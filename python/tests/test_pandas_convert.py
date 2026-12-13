"""XtX._pandas: polars series and data frames as pandas without pyarrow, to
the types of polars' own to_pandas() (compared here, where pyarrow is
installed)."""

import pandas as pd
import pytest

from XtX import _pandas

pl = pytest.importorskip("polars")
nw = pytest.importorskip("narwhals")


def columns():
    return [
        pl.Series("str", ["b", None, "a", "b"]),
        pl.Series("cat", ["b", None, "a", "b"], dtype=pl.Categorical),
        pl.Series("enum", ["b", None, "a", "b"], dtype=pl.Enum(["b", "a", "c"])),
        pl.Series("int", [1, 2, 3, 4]),
        pl.Series("int_null", [1, None, 3, 4]),
        pl.Series("f32", [1.5, None, 3, 4], dtype=pl.Float32),
        pl.Series("bool", [True, False, True, False]),
        pl.Series("bool_null", [True, None, True, False]),
        pl.Series("i8", [1, 2, 3, 4], dtype=pl.Int8),
        pl.Series("u16", [1, 2, 3, 4], dtype=pl.UInt16),
        pl.Series("date", [1, 2, 3, None]).cast(pl.Date),
    ]


@pytest.mark.parametrize("s", columns(), ids=lambda s: s.name)
def test_series_as_to_pandas(s):
    pytest.importorskip("pyarrow")
    ref = s.to_pandas()
    pd.testing.assert_series_equal(_pandas._convert(s), ref)
    pd.testing.assert_series_equal(_pandas._convert(nw.from_native(s, series_only=True)), ref)


def test_frame_as_to_pandas():
    pytest.importorskip("pyarrow")
    df = pl.DataFrame(columns())
    pd.testing.assert_frame_equal(_pandas._convert(df), df.to_pandas())
    pd.testing.assert_frame_equal(_pandas._convert(nw.from_native(df)), df.to_pandas())


def test_without_pyarrow():
    # the categories and their order, without pyarrow too
    s = _pandas.to_pandas(pl.Series("e", ["b", None, "a"], dtype=pl.Enum(["b", "a", "c"])))
    assert list(s.cat.categories) == ["b", "a", "c"] and s.cat.ordered and s.isna().tolist() == [False, True, False]
    s = _pandas.to_pandas(nw.from_native(pl.Series("s", ["x", None]), series_only=True))
    assert s.tolist()[0] == "x" and s.isna().tolist() == [False, True]
