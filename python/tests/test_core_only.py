"""Without formulas, XtX needs NumPy and SciPy only: the core runs, and imports nothing else, when the packages
of the `formula` extra are not installed."""

import subprocess
import sys

import numpy as np
import pytest

import XtX
from XtX._groups import factorize

SCRIPT = """
import sys

OPTIONAL = {"pandas", "formulaic", "narwhals", "polars", "pyarrow", "duckdb"}


class Missing:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in OPTIONAL:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)


sys.meta_path.insert(0, Missing())
import pickle
import numpy as np
import scipy.sparse.linalg as sla
import XtX

x, g = np.arange(1.0, 9.0), np.array([0, 1, 2, 1] * 2)
labels = np.array(list("abcabcab"))


def design(x, **rows):
    return XtX.from_blocks([dict(names=["1"]), dict(names=["x"], values=[x]),
                            dict(names=["b", "c"], positions=[1, 2], codes=g)], **(rows or {"n": 8}))


D = design(x)
X, w = np.asarray(D), np.arange(8.0)
same = np.testing.assert_allclose
same(D.crossprod(weights=w), X.T @ (w[:, None] * X))
same(D[[1, 5]] @ np.ones(4), X[[1, 5]].sum(1))
J = design(x + 1) - D
same(XtX.quadratic_diagonal(J, np.eye(4)), np.ones(8))
valid = x > 2
same(design(x + 1, valid=valid) - design(x, valid=valid), np.asarray(J)[valid])
s = XtX.design_statistic(D, "sum", by=labels)
same(s, [X[labels == k].sum(0) for k in "abc"])
assert list(s.index) == list("abc") and "b" in repr(s)
same(XtX.design_statistic(D, "mean"), X.mean(0))
groups = XtX.design_groups(D, {"k": labels, "g": g})
same(XtX.design_statistic(D, by=groups), groups.T @ D)
assert np.array_equal(XtX.design_groups(D, {"k": labels, "g": g}, levels=groups.levels).codes, groups.codes)
assert "k" in repr(groups)
try:
    D.to_formulaic()
except ImportError as e:
    assert "pip install formulaic" in str(e), e
else:
    raise AssertionError("to_formulaic() needs formulaic")
with XtX.design_fuse() as out:
    d1 = D @ np.zeros(4) - w
    out.output(scores=XtX.design_statistic(D, "sum", by=labels, weights=d1))
scores = out["scores"]
same(scores.values.sum(0), D.T @ (-w))
assert XtX.design_groups(D, labels).G == 3 and D.crossprod(by=labels).shape == (3, 4, 4)
XtX.qr(D), XtX.gram_operator(D), D.to_sparse(), sla.lsqr(D, w), pickle.loads(pickle.dumps(D))
same(XtX.from_array(X).crossprod(), X.T @ X)
assert XtX.design_reduce(D, lambda x: x.sum()).shape == (4,)
assert XtX.design_finite(D)
try:
    XtX.FormulaicMaterializer
except ImportError as e:
    assert "pip install formulaic" in str(e), e
else:
    raise AssertionError("formulas worked without formulaic")
assert not OPTIONAL & {m.split(".")[0] for m in sys.modules}
"""


def test_core_without_optional_packages():
    out = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


@pytest.mark.parametrize("values", [
    [3, 1, 3, 2], [2.5, -0.0, 0.0, 1e300], [True, False, True, True], ["b", "a", "é", "B"],
    [2**40, 5, -(2**40), 5], [2**53, -(2**53), 2**53 - 1, 2**53], [2**53 + 1, 2**53, 2**53 + 1, 0],
    [-(2**31), 0, 2**31, 0], np.array([2**64 - 1, 0, 1, 0], dtype=np.uint64), np.array([1, 2, 1, 3], dtype=np.int8),
    np.array(["2020-01-02", "2019-01-01", "2020-01-02", "2021-01-01"], dtype="datetime64[D]"),
    np.array(["x", 3, "a", 2.5], dtype=object), np.array([], dtype=np.int64), np.array([], dtype=object),
])
@pytest.mark.parametrize("sort", [True, False])
def test_factorize_against_pandas(values, sort):
    pd = pytest.importorskip("pandas")
    a = np.asarray(values)
    codes, G, levels = factorize(a, "missing", sort)
    ref, uniques = pd.factorize(a, sort=sort)
    np.testing.assert_array_equal(codes, ref + 1)
    assert codes.dtype == np.int32 and G == len(uniques)
    assert levels.tolist() == np.asarray(uniques).tolist()


@pytest.mark.parametrize("values", [[1.0, np.nan], np.array(["a", None], dtype=object),
                                    np.array([1, float("nan")], dtype=object),
                                    np.array(["2020-01-01", "NaT"], dtype="datetime64[D]")])
def test_missing_labels(values):
    D = XtX.from_array(np.ones((2, 1)))
    for f in (lambda: XtX.design_statistic(D, by=values), lambda: XtX.design_groups(D, values)):
        with pytest.raises(ValueError, match="missing"):
            f()


def test_levels_of_other_types():
    D = XtX.from_array(np.ones((5, 1)))
    # integers against float levels, exactly; absent and missing keys give code 0
    g = XtX.design_groups(D, np.array([1, 3, 2, 7, 1]), levels={"k": np.array([3.0, 1.0, 2.5])})
    np.testing.assert_array_equal(g.codes, [2, 1, 0, 0, 2])
    big = 2**53
    g = XtX.design_groups(D, np.array([big, big + 1, 0, 0, big]), levels={"k": np.array([float(big)])})
    np.testing.assert_array_equal(g.codes, [1, 0, 0, 0, 1])
    g = XtX.design_groups(D, np.array([1.0, np.nan, 3.0, 1.0, 9.0]), levels={"k": np.array([1.0, 3.0])})
    np.testing.assert_array_equal(g.codes, [1, 0, 2, 1, 0])
    # two keys: a pair is found only when both match in the same row of the levels
    g = XtX.design_groups(D, {"a": [1, 1, 2, 2, 5], "b": list("xyxyx")}, levels={"a": [2, 1], "b": ["x", "y"]})
    np.testing.assert_array_equal(g.codes, [0, 2, 1, 0, 0])
    for bad in ({"k": [1, 1]}, {"k": [1.0, np.nan]}, {"a": [1], "b": [2]}, [1, 2], {}):
        with pytest.raises(ValueError, match="levels"):
            XtX.design_groups(D, np.arange(5), levels=bad)


def test_group_statistics():
    D = XtX.from_blocks([dict(names=["1"]), dict(names=["x"], values=[np.arange(4.0)])], n=4)
    s = XtX.design_statistic(D, by=["b", "a", "b", "a"])
    assert s.shape == (2, 2) and len(s) == 2 and s.columns == ["1", "x"] and list(s.levels) == ["by"]
    np.testing.assert_array_equal(s["x"], [4.0, 2.0])
    np.testing.assert_array_equal(np.asarray(s), s.values)
    for key, error in (("z", KeyError), (0, TypeError)):
        with pytest.raises(error):
            s[key]


@pytest.mark.parametrize("make", ["Categorical", "Enum", "String", "pandas", "pyarrow", "dictionary", "narwhals"])
def test_categorical_labels(make):
    pd, pl = pytest.importorskip("pandas"), pytest.importorskip("polars")
    values = ["m", "z", "a", "m"]
    if make == "pandas":
        key = pd.Series(pd.Categorical(values, categories=["z", "q", "m", "a"]))
    elif make in ("pyarrow", "dictionary"):
        pa = pytest.importorskip("pyarrow")
        key = pa.chunked_array([values[:2], values[2:]])
        key = key.dictionary_encode() if make == "dictionary" else key
    else:
        dtype = {"Enum": pl.Enum(["z", "q", "m", "a"]), "Categorical": pl.Categorical}.get(make, pl.String)
        key = pl.Series("k", values, dtype=dtype)
        if make == "narwhals":
            key = pytest.importorskip("narwhals").from_native(key, series_only=True)
    order = {"pandas": "zma", "Enum": "zma", "Categorical": "mza", "dictionary": "mza"}.get(make, "amz")
    D = XtX.from_array(np.arange(4.0)[:, None])
    g = XtX.design_groups(D, key)
    (levels,) = g.levels.values()
    assert "".join(levels) == order
    assert "".join(levels[g.codes - 1]) == "mzam"
    # labels given directly are sorted by value
    assert "".join(XtX.design_statistic(D, by=key).index) == "amz"
    if make in ("Categorical", "Enum", "String"):
        with pytest.raises(ValueError, match="missing"):
            XtX.design_groups(D, pl.Series(["m", None, "a", "m"], dtype=key.dtype))
