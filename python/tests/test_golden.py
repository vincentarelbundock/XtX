"""Golden fixtures shared with the R package (r/inst/tinytest/test_golden.R).

The data and the expected results are written by r/inst/golden/make.R as hex
floats, computed in R at threads = 1. Here XtX for Python recomputes them.
The contract (r/inst/golden/README.md): the matrix and the quantities whose
arithmetic the shared C core controls are compared bit for bit; the
quantities that go through BLAS (blas_bounds()) are compared within an error
bound of the BLAS's summation order, since R and Python may load different
BLAS libraries or kernels. XTX_GOLDEN_BITWISE=1 compares everything bit for
bit (for an environment whose BLAS is known to be R's).

Without the fixtures (a standalone checkout of the Python package) the module
is skipped; in the repository, test_golden_presence.py fails instead.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from formulaic import model_matrix

import XtX
from _frames import moments
from XtX._design import quadratic_diagonal

GOLDEN = Path(__file__).resolve().parents[2] / "r" / "inst" / "golden"
FILES = ("data.txt", "cases.txt", "results.txt", "scales.csv", "qr.csv", "gram.csv", "selected.csv")

if not all((GOLDEN / f).is_file() for f in FILES):
    pytest.skip(f"golden fixtures not found in {GOLDEN} (standalone checkout)", allow_module_level=True)

STRICT = os.environ.get("XTX_GOLDEN_BITWISE") == "1"

# Unit roundoff and gamma_k = k u / (1 - k u), the bound on the relative
# error of a sum of k terms in any order (Higham, Accuracy and Stability of
# Numerical Algorithms, 2nd ed., section 3.1).
U = np.finfo(np.float64).eps / 2


def gamma(k):
    return k * U / (1 - k * U)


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


def blas_bounds(r, y, w):
    """For each quantity that goes through BLAS (dsyrk, dgemm, dgemv, dtrmm
    in c/src/structured.c and c/src/contract.c), (M, m): M the same product
    with the absolute values of the exact inputs, m the number of summands of
    an entry. Two implementations that sum in different orders each have an
    error of at most gamma_K * M, K = m + 4 (the products of up to 5 factors:
    weights, interactions, V), so they differ by at most 2 gamma_K M."""
    X = np.abs(r["X"])
    n, p = X.shape
    ay, aw, b, V = np.abs(y)[:, None], np.abs(w)[:, None], np.abs(r["b"]), np.abs(r["V"])
    G, Gw = X.T @ X, X.T @ (aw * X)
    return {
        "xtx": (G, n), "mo_xtx": (G, n),
        "wxtx": (Gw, n), "w_mo_xtx": (Gw, n),
        "xty": (X.T @ ay, n), "mo_xty": (X.T @ ay, n), "w_mo_xty": (X.T @ (aw * ay), n),
        "colsums": (X.sum(axis=0), n),
        "xb": (X @ b, p),
        "quad": (np.sum((X @ V) * X, axis=1), p * p),
    } | ({} if X87 else moment_bounds(y, w))


# The core sums the response moments in long double (as R's sum() does): the
# fixtures were written with x87's 64-bit significand, and where long double
# is another type (double on arm64 macOS and MSVC, binary128 on Linux arm64)
# yty and tss are held to the bound of a sum, M from |z| and |z| + |zbar|.
X87 = np.finfo(np.longdouble).nmant == 63


def moment_bounds(y, w):
    n, ay, aw = len(y), np.abs(y), np.abs(w)
    yb, ybw = abs(np.mean(y)), abs(np.average(y, weights=w))
    return {"mo_yty": (np.sum(ay * ay), n), "w_mo_yty": (np.sum(aw * ay * ay), n),
            "mo_tss": (np.sum((ay + yb) ** 2), n), "w_mo_tss": (np.sum(aw * (ay + ybw) ** 2), n)}


def bits(a):
    return np.ascontiguousarray(a, dtype=np.float64).view(np.int64)


def compare(key, got, expected, bound=None):
    """The problems with `got` (a list of strings, empty if none)."""
    got = np.asarray(got, dtype=np.float64).reshape(expected.shape)
    if bound is None or STRICT:
        bad = bits(got) != bits(expected)
        return [f"{key}: {bad.sum()} of {bad.size} entries differ in their bits"] if bad.any() else []
    M, m = bound
    tol = 2 * gamma(m + 4) * np.asarray(M, dtype=np.float64).reshape(expected.shape)
    out = []
    if np.any(np.isnan(got) != np.isnan(expected)):
        out.append(f"{key}: NaN entries differ")
    if np.any((np.isinf(got) | np.isinf(expected)) & (got != expected)):
        out.append(f"{key}: infinite entries differ")
    fin = np.isfinite(got) & np.isfinite(expected)
    d = np.where(fin, np.abs(got - expected), 0.0)
    over = d > tol  # (a structural zero, M = 0, must be exactly zero)
    if over.any():
        ratio = np.max(d[over] / np.maximum(tol[over], np.finfo(float).tiny))
        out.append(f"{key}: {over.sum()} of {over.size} entries beyond the bound "
                   f"(max abs diff {d.max():.3g}, up to {ratio:.3g} times the bound)")
    sign = fin & (np.abs(expected) > tol) & (np.sign(got) != np.sign(expected))
    if sign.any():
        out.append(f"{key}: {sign.sum()} entries change sign")
    return out


@pytest.fixture(autouse=True)
def one_thread():
    old = XtX.options()["threads"]
    XtX.options(threads=1)
    yield
    XtX.options(threads=old)


@pytest.mark.parametrize("case", list(CASES))
def test_formulaic_matrix_is_R_matrix(case):
    """The case is admissible: formulaic's matrix is model.matrix()'s."""
    mm = model_matrix(CASES[case], DATA).rhs.to_numpy(dtype=np.float64)
    assert np.array_equal(bits(mm), bits(RES[case]["X"]))


@pytest.mark.parametrize("case", list(CASES))
def test_golden(case):
    """Every quantity of the case; all the problems are reported."""
    r = RES[case]
    D = XtX.design_matrix(CASES[case], DATA)
    y, w, by = DATA["y"].to_numpy(), DATA["w"].to_numpy(), DATA["by"].to_numpy()
    got = {
        "X": np.asarray(D),
        "xtx": D.crossprod(),
        "wxtx": D.crossprod(weights=w),
        "xty": D.T @ y,
        "xb": D @ r["b"][:, 0],
        "quad": quadratic_diagonal(D, r["V"]),
        "colsums": D.sum(),
        "gsum": XtX.design_statistic(D, "sum", by=by).to_numpy(),
    }
    for pre, wt in (("", None), ("w_", w)):
        mo = moments(D, y, weights=wt)
        for k in ("xtx", "xty", "yty"):
            got[f"{pre}mo_{k}"] = mo[k]
    bounds = blas_bounds(r, y, w)
    problems = []
    for key, g in got.items():
        problems += compare(key, g, r["w_mo_xtx" if key == "wxtx" else key], bounds.get(key))
    assert not problems, f"{case}:\n" + "\n".join(problems)


@pytest.mark.parametrize("dense", [False, True])
def test_extreme_scales(dense):
    data = pd.read_csv(GOLDEN / "scales.csv")
    base = XtX.design_matrix(data[["x"]].to_numpy()) if dense else XtX.design_matrix("0 + x", data)
    design = base * data.scale.to_numpy()
    X = data[["expected"]].to_numpy()
    w = np.arange(1., len(data) + 1)
    with np.errstate(over="raise", invalid="raise"):
        np.testing.assert_allclose(design.crossprod(), X.T @ X)
        np.testing.assert_allclose(design.crossprod(weights=w), X.T @ (X * w[:, None]))
        np.testing.assert_allclose(quadratic_diagonal(design, [[1.]]), X[:, 0] ** 2)
        mom = moments(design, w)
        np.testing.assert_allclose(mom["xtx"], X.T @ X)
        np.testing.assert_allclose(mom["xty"], X.T @ w)
        np.testing.assert_allclose(design @ [1e150], X @ [1e150])
        np.testing.assert_allclose(design.T @ (w * 1e150), X.T @ (w * 1e150))


def test_qr_boundaries():
    for x, y, coef, delta, rank in pd.read_csv(GOLDEN / "qr.csv").itertuples(index=False, name=None):
        q = XtX.qr(XtX.design_matrix("0 + x", pd.DataFrame({"x": [x] * 4})))
        np.testing.assert_allclose(q.coef([y] * 4), [coef], atol=0, rtol=1e-12)
        D = XtX.design_matrix("0 + x + z", pd.DataFrame({"x": [1., 0.], "z": [1., delta]}))
        assert XtX.qr(D).rank == rank


def test_grouped_gram_boundaries():
    for n, p, width in pd.read_csv(GOLDEN / "gram.csv").itertuples(index=False, name=None):
        levels = np.arange(n) % p
        D = XtX.design_matrix("0 + f", pd.DataFrame({"f": pd.Categorical(np.tile(levels, 2))}))
        actual = D[:, :width].crossprod(by=np.repeat([0, 1], n))
        expected = np.diag(np.bincount(levels)[:width])
        np.testing.assert_array_equal(actual, np.stack([expected, expected]))


def test_centered_and_repeated_columns():
    d = pd.read_csv(GOLDEN / "selected.csv")
    D = XtX.design_matrix("1 + x", d)
    q = XtX.qr(D)
    np.testing.assert_allclose(q.coef(3 * d.x - 2), [-2., 3.], atol=1e-7, rtol=0)
    J = D * d.s.to_numpy() - D * d.t.to_numpy()
    V = np.array([[1e16, 1.], [-1e16, 1.]])
    np.testing.assert_array_equal(quadratic_diagonal(J[:, [0, 0]], V), d.quad)
