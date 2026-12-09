"""Golden fixtures shared with the R package (r/inst/tinytest/test_golden.R).

The data and the expected results are written by r/inst/golden/make.R as hex
floats, computed in R at threads = 1. Here XtX for Python recomputes them and
the results are compared bit for bit, except the operations listed in
NOT_YET_BITWISE: those agree to rounding only, because the two packages do
not yet share the C loop that computes them. Empty it when they do.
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
# Entries are a key (all cases) or a (case, key) pair. Today only the
# response moment yty = z'Wz differs: numpy's pairwise sum against R's
# sequential loop (xtx_fe_moments, r/src/fused.c). Kata follow-up: share
# that loop in the C core and use it in design_moments.
NOT_YET_BITWISE = {"mo_yty", "w_mo_yty"}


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
