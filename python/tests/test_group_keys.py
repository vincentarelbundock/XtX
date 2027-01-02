"""The groups of a key are decided in the C core (c/src/keys.c): the cases of r/inst/golden/groups.txt, which
r/inst/tinytest/test_group_keys.R runs too."""

from pathlib import Path

import numpy as np
import pytest

import XtX
from XtX import _core
from XtX._groups import factorize

pd = pytest.importorskip("pandas")
FILE = Path(__file__).parents[2] / "r" / "inst" / "golden" / "groups.txt"
TYPES = {"int": np.int32, "double": np.float64, "logical": bool}


def _cases():
    if not FILE.exists():
        return []
    out = []
    for line in FILE.read_text(encoding="utf-8").splitlines():
        what, *fields = line.split("\t")
        if what == "case":
            out.append({"name": fields[0]})
        elif not line.startswith("#"):
            out[-1].setdefault(what, []).append(fields)
    return out


def _vector(fields, values=()):
    kind, *x = fields
    if kind == "factor":
        return pd.Categorical([None if v == "NA" else v for v in x], categories=values)
    if kind == "text":
        return np.array([None if v == "NA" else v for v in x], dtype=object)
    x = [float("nan") if v == "NA" else float(v) for v in x]
    if kind == "int" and np.isnan(x).any():  # (NumPy has no missing integer)
        kind = "double"
    return np.array(x, dtype=TYPES[kind])


@pytest.mark.skipif(not FILE.exists(), reason="the fixtures are in the repository")
def test_the_cases_are_read():
    assert len(_cases()) >= 20


@pytest.mark.parametrize("case", _cases(), ids=lambda c: c["name"])
def test_same_groups_as_in_r(case):
    values = case.get("values", [()])[0]
    key = {f"v{j}": _vector(k, values) for j, k in enumerate(case["key"], 1)}
    n = len(key["v1"])
    D = XtX.from_array(np.ones((n, 1)))
    if "known" in case:
        known = {f"v{j}": _vector(k) for j, k in enumerate(case["known"], 1)}
        if "problem" in case:
            with pytest.raises(ValueError, match="no repeated rows"):
                XtX.design_groups(D, key, levels=known)
        else:
            assert XtX.design_groups(D, key, levels=known).codes.tolist() == list(map(int, case["match"][0]))
        return
    if "missing" in case:
        with pytest.raises(ValueError, match=f"`v{case['missing'][0][0]}` has missing"):
            XtX.design_groups(D, key)
        return
    g = XtX.design_groups(D, key)
    assert g.codes.dtype == np.int32 and g.codes.tolist() == list(map(int, case["codes"][0]))
    assert g.counts.tolist() == list(map(int, case["counts"][0]))
    assert g.G == len(case["level"][0]) - 1
    for got, want in zip(g.levels.values(), case["level"], strict=True):
        want = _vector(want)
        assert got.tolist() == want.tolist()
        assert not np.signbit(got[got == 0]).any() if want.dtype.kind == "f" else True


def test_many_levels():
    rng = np.random.default_rng(3)
    n = 20000
    x = rng.choice(np.r_[rng.normal(size=3000) * 10.0**rng.integers(-300, 300, 3000), -1, 0, 1], n)
    for v in (x, np.fmod(x, 7).astype(np.float32), rng.choice(rng.integers(-2**63, 2**63 - 1, 5000), n),
              rng.choice(rng.integers(0, 2**64 - 1, 5000, dtype=np.uint64), n),
              rng.integers(-2**31, 2**31, 5000)[rng.integers(0, 5000, n)].astype(np.int32),
              rng.integers(0, 2**62, 5000)[rng.integers(0, 5000, n)].astype("M8[ns]")):
        codes, G, (levels,) = factorize(["v"], [v])
        u, inverse = np.unique(v, return_inverse=True)
        assert levels.dtype == v.dtype and G == len(u)
        np.testing.assert_array_equal(levels, u)
        np.testing.assert_array_equal(codes, inverse + 1)
        order = rng.permutation(G)
        at, problem = _core.key_match([v], [u[order]])
        assert problem == 0
        np.testing.assert_array_equal(order[at - 1], inverse)


def _objects(x):
    out = np.empty(len(x), dtype=object)
    out[:] = x
    return out


def _as_python(a):
    """The codes and the levels of strings by their definition."""
    levels = sorted(set(a.tolist()))
    at = {v: k for k, v in enumerate(levels, 1)}
    return [at[v] for v in a.tolist()], levels


@pytest.mark.parametrize("n", [0, 1, 2, 40, 5000])
@pytest.mark.parametrize("chars", ["ab", "0123456789", "aé\u0101", "x\U0001f600\uffff\ue000"])
def test_codes_of_strings(n, chars):
    rng = np.random.default_rng(n)
    x = ["".join(rng.choice(list(chars), size=k)) for k in rng.integers(0, 12, n)]
    objects, fixed = _objects(x), np.array(x, dtype="U12")
    record = np.zeros(n, dtype=[("skew", "i1"), ("o", object), ("u", "U12")])
    record["o"], record["u"] = objects, fixed
    for a in (objects, fixed, fixed.astype(fixed.dtype.newbyteorder()), objects[::-2], fixed[::-2], record["o"], record["u"]):
        codes, levels = _core.text_codes(a)
        assert codes.dtype == np.int32 and (codes.tolist(), levels) == _as_python(a)
        assert all(type(v) is str for v in levels)
    if n:
        g = XtX.design_groups(XtX.from_array(np.ones((n, 1))), {"k": objects})
        assert (g.codes.tolist(), g.levels["k"].tolist()) == _as_python(objects)
        s = XtX.design_statistic(np.ones((n, 1)), "sum", by=fixed)
        assert s.index.tolist() == _as_python(fixed)[1]
        assert np.asarray(s)[:, 0].tolist() == np.bincount(_as_python(fixed)[0])[1:].tolist()


class _Text(str):
    pass


@pytest.mark.parametrize("x", [["b", "a\0b", "a", "b"], ["\ud800", "a", "\ud800", "b"], [np.str_("b"), "a", "b", "b"],
                               [_Text("b"), "a", "b", "b"], [2, "a", 1, "b"]], ids=["nul", "surrogate", "numpy", "subclass", "mixed"])
def test_strings_that_the_core_cannot_order(x):
    a = _objects(x)
    assert _core.text_codes(a) is None
    levels = sorted(set(x), key=lambda v: (isinstance(v, str), v))
    g = XtX.design_groups(XtX.from_array(np.ones((4, 1))), {"k": a})
    assert g.levels["k"].tolist() == levels and g.codes.tolist() == [levels.index(v) + 1 for v in x]


@pytest.mark.parametrize("missing", [None, float("nan"), pd.NA, pd.NaT])
def test_a_missing_string_is_an_error(missing):
    a = _objects(["b", missing, "a"])
    assert _core.text_codes(a) is None
    with pytest.raises(ValueError, match="missing values"):
        XtX.design_groups(XtX.from_array(np.ones((3, 1))), {"k": a})


def test_text_codes_takes_vectors_of_strings():
    for bad in (np.zeros(3), np.array([["a"]]), ["a"], np.array(["a"], dtype="S1")):
        with pytest.raises(TypeError, match="vector of strings"):
            _core.text_codes(bad)


def test_whole_numbers_of_any_type_are_compared_exactly():
    big = [2**63 - 1, 2**63, 2**63 + 2048, 2**53 + 1, 5]
    known = [np.array([float(2**63), 5.0, float(2**53)])]
    assert _core.key_match([np.array(big, dtype=np.uint64)], known)[0].tolist() == [0, 1, 0, 0, 2]
    assert _core.key_match([np.array([2**53 + 1, -(2**63)])], [np.array([-(2.0**63), 2.0**53])])[0].tolist() == [0, 1]
    day = np.array(["2020-01-02", "NaT", "2021-01-01"], dtype="M8[D]")
    D = XtX.from_array(np.ones((3, 1)))
    assert XtX.design_groups(D, day, levels={"k": day[[2, 0]].astype("M8[ns]")}).codes.tolist() == [2, 0, 1]
    for bad in ([], [np.array(["a"])], [np.arange(2), np.arange(3)], np.arange(3)):
        with pytest.raises((TypeError, ValueError)):
            _core.key_groups(bad)


@pytest.mark.parametrize("dtype", ["M8[ns]", "M8[us]", "M8[D]", "m8[s]"])
def test_times_of_another_byte_order(dtype):
    v = np.array([300, 1, 256, 300], dtype=np.int64).astype(dtype)
    swapped = v.astype(v.dtype.newbyteorder("S"))
    codes, G, (levels,) = factorize(["v"], [swapped])
    assert G == 3 and codes.tolist() == [3, 1, 2, 3]
    np.testing.assert_array_equal(levels, np.unique(v))
    for known in (levels, np.unique(v)):
        assert _core.key_match([swapped], [known])[0].tolist() == [3, 1, 2, 3]
    D = XtX.from_array(np.ones((4, 1)))
    swapped[1] = "NaT"
    with pytest.raises(ValueError, match="missing"):
        XtX.design_groups(D, swapped)
    assert XtX.design_groups(D, swapped, levels={"k": np.unique(v)}).codes.tolist() == [3, 0, 2, 3]


def test_numbers_of_another_byte_order():
    for v in (np.array([300, 1, 256]), np.array([300, 1, 256], dtype=np.uint64), np.array([1.5, -2, 1e10]), np.array([3, 1, 2], dtype=np.int16)):
        swapped = v.astype(v.dtype.newbyteorder("S"))
        codes, _, (levels,) = factorize(["v"], [swapped])
        np.testing.assert_array_equal(levels[codes - 1], v)


@pytest.mark.skipif(np.finfo(np.longdouble).nmant <= 52, reason="long double is double here")
def test_a_type_with_more_digits_than_double_is_an_error():
    one = np.longdouble(1)
    v = np.array([one, np.nextafter(one, one + 1)])
    assert v[0] != v[1]
    D = XtX.from_array(np.ones((2, 1)))
    with pytest.raises(TypeError, match="more digits than float64"):
        XtX.design_groups(D, v)
    with pytest.raises(TypeError, match="more digits than float64"):
        XtX.design_groups(D, np.ones(2), levels={"k": v})
    assert factorize(["v"], [np.array([2, 1], dtype=np.float16)])[0].tolist() == [2, 1]
