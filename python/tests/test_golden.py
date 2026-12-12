"""Golden fixtures shared with the R package (r/inst/tinytest/test_golden.R).

The data and the expected results are written by r/inst/golden/make.R as hex
floats, computed in R at threads = 1. Here XtX for Python recomputes them and
the results are compared bit for bit, except the operations listed in
NOT_YET_BITWISE (empty now): operations that agree to rounding only, if any.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from formulaic import model_matrix

import XtX

GOLDEN = Path(__file__).resolve().parents[2] / "r" / "inst" / "golden"

pytestmark = pytest.mark.skipif(
    not (GOLDEN / "results.txt").exists(),
    reason=f"golden fixtures not found in {GOLDEN} (run from the repository, not a standalone checkout)",
)

# Operations that agree with R to rounding only (rtol 1e-13), not bitwise.
# Entries are a key (all cases) or a (case, key) pair. Empty: the response
# moments (yty, tss) come from the same C loop in R and Python
# (xtx_core_moments, c/src/structured.c), so they agree bit for bit.
NOT_YET_BITWISE = set()


def _hex(tokens):
    return np.array([float.fromhex(t) for t in tokens], dtype=np.float64)


def _load():
    rows = [ln.split("\t") for ln in (GOLDEN / "data.txt").read_text().splitlines()]
    data = pd.DataFrame(rows[1:], columns=rows[0])
    for v in ("y", "x", "z", "w"):
        data[v] = _hex(data[v])
    data["by"] = data["by"].astype(int)
    for v in ("f", "g"):  # sorted levels, as R's factor()
        data[v] = pd.Categorical(data[v], categories=sorted(data[v].unique()))
    cases = dict(ln.split("\t") for ln in (GOLDEN / "cases.txt").read_text().splitlines())
    lines = (GOLDEN / "results.txt").read_text().splitlines()
    res = {}
    for i in range(0, len(lines), 2):
        _, case, key, nr, nc = lines[i].split(" ")
        # column-major
        res.setdefault(case, {})[key] = _hex(lines[i + 1].split(" ")).reshape((int(nc), int(nr))).T
    return data, cases, res


DATA, CASES, RES = _load()


def bits(a):
    return np.ascontiguousarray(a, dtype=np.float64).view(np.int64)


def check(case, key, got, expected):
    got = np.asarray(got, dtype=np.float64).reshape(expected.shape)
    if (case, key) in NOT_YET_BITWISE or key in NOT_YET_BITWISE:
        assert np.allclose(got, expected, rtol=1e-13, atol=0), f"{case}/{key}"
    else:
        assert np.array_equal(bits(got), bits(expected)), f"{case}/{key}"


@pytest.fixture(autouse=True)
def one_thread():
    old = XtX.threads()
    XtX.threads(1)
    yield
    XtX.threads(old)


@pytest.mark.parametrize("case", list(CASES))
def test_formulaic_matrix_is_R_matrix(case):
    """The case is admissible: formulaic's matrix is model.matrix()'s."""
    mm = model_matrix(CASES[case], DATA).rhs.to_numpy(dtype=np.float64)
    assert np.array_equal(bits(mm), bits(RES[case]["X"]))


@pytest.mark.parametrize("case", list(CASES))
def test_golden(case):
    r = RES[case]
    D = XtX.design_matrix(CASES[case], DATA)
    y, w, by = DATA["y"].to_numpy(), DATA["w"].to_numpy(), DATA["by"].to_numpy()
    check(case, "X", np.asarray(D), r["X"])
    check(case, "xtx", D.crossprod(), r["xtx"])
    check(case, "wxtx", D.crossprod(w), r["w_mo_xtx"])
    check(case, "xty", D.T @ y, r["xty"])
    check(case, "xb", D @ r["b"][:, 0], r["xb"])
    check(case, "quad", XtX.quadratic_diagonal(D, r["V"]), r["quad"])
    check(case, "colsums", D.sum(), r["colsums"])
    check(case, "gsum", XtX.design_statistic(D, "sum", by=by).to_numpy(), r["gsum"])
    for pre, wt in (("", None), ("w_", w)):
        mo = XtX.design_moments(D, y, wt)
        for k in ("xtx", "xty", "yty", "tss"):
            check(case, f"{pre}mo_{k}", mo[k], r[f"{pre}mo_{k}"])


@pytest.mark.parametrize("dense", [False, True])
def test_extreme_scales(dense):
    data = pd.read_csv(GOLDEN / "scales.csv")
    base = XtX.design_matrix(data[["x"]].to_numpy()) if dense else XtX.design_matrix("0 + x", data)
    design = base * data.scale.to_numpy()
    X = data[["expected"]].to_numpy()
    w = np.arange(1., len(data) + 1)
    with np.errstate(over="raise", invalid="raise"):
        np.testing.assert_allclose(design.crossprod(), X.T @ X)
        np.testing.assert_allclose(design.crossprod(w), X.T @ (X * w[:, None]))
        np.testing.assert_allclose(XtX.quadratic_diagonal(design, [[1.]]), X[:, 0] ** 2)
        mom = XtX.design_moments(design, w)
        np.testing.assert_allclose(mom["xtx"], X.T @ X)
        np.testing.assert_allclose(mom["xty"], X.T @ w)
        np.testing.assert_allclose(design @ [1e150], X @ [1e150])
        np.testing.assert_allclose(design.T @ (w * 1e150), X.T @ (w * 1e150))
