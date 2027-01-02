"""Golden fixtures shared with the R package (r/inst/tinytest/test_golden.R).

The fixtures store the model.matrix() inputs and independent dense R
references as hex floats. Check finite inputs exactly, including signed
zeros. Bound the error of reductions using their absolute contributions.
See r/inst/golden/README.md.

Without the fixtures (a standalone checkout of the Python package) the module
is skipped; in the repository, test_golden_presence.py fails instead.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from formulaic import model_matrix

import XtX
from _frames import design_matrix, moments
from _roundoff import assert_within_roundoff
from XtX import quadratic_diagonal

GOLDEN = Path(__file__).resolve().parents[2] / "r" / "inst" / "golden"
FILES = ("data.txt", "cases.txt", "results.txt", "scales.csv", "qr.csv", "gram.csv", "selected.csv")

if not all((GOLDEN / f).is_file() for f in FILES):
    pytest.skip(f"golden fixtures not found in {GOLDEN} (standalone checkout)", allow_module_level=True)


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


def reduction_bounds(r, y, w, by):
    """Absolute contribution totals and number of terms per output."""
    X = np.abs(r["X"])
    _, group, counts = np.unique(by, return_inverse=True, return_counts=True)
    grouped = np.zeros((len(counts), X.shape[1]))
    np.add.at(grouped, group, X)
    n, p = X.shape
    ay, aw, b, V = np.abs(y)[:, None], np.abs(w)[:, None], np.abs(r["b"]), np.abs(r["V"])
    G, Gw = X.T @ X, X.T @ (aw * X)
    return {
        "xtx": (G, n), "mo_xtx": (G, n),
        "wxtx": (Gw, n), "w_mo_xtx": (Gw, n),
        "xty": (X.T @ ay, n), "mo_xty": (X.T @ ay, n), "w_mo_xty": (X.T @ (aw * ay), n),
        "colsums": (X.sum(axis=0), n), "gsum": (grouped, counts.max()),
        "xb": (X @ b, p),
        "quad": (np.sum((X @ V) * X, axis=1), p * p),
        # The response products use NumPy @,
        # whose BLAS summation order can differ from the R fixtures.
        "mo_yty": (np.sum(ay * ay), n),
        "w_mo_yty": (np.sum(aw * ay * ay), n),
    }


def exact_entries(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return np.array_equal(a, b, equal_nan=True) and np.array_equal(np.signbit(a[a == 0]), np.signbit(b[b == 0]))


def compare(key, got, expected, bound=None):
    """The problems with `got` (a list of strings, empty if none)."""
    got = np.asarray(got, dtype=np.float64)
    if key == "X":
        return [] if exact_entries(got, expected) else ["X: model matrix entries differ"]
    got = got.reshape(expected.shape)
    M, m = bound
    try:
        assert_within_roundoff(got, expected, np.asarray(M).reshape(expected.shape), m)
    except AssertionError as error:
        return [f"{key}: {error}"]
    return []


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
    assert exact_entries(mm, RES[case]["X"])


@pytest.mark.parametrize("case", list(CASES))
def test_golden(case):
    """Every quantity of the case; all the problems are reported."""
    r = RES[case]
    D = design_matrix(CASES[case], DATA)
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
    bounds = reduction_bounds(r, y, w, by)
    problems = []
    for key, g in got.items():
        problems += compare(key, g, r["w_mo_xtx" if key == "wxtx" else key], bounds.get(key))
    assert not problems, f"{case}:\n" + "\n".join(problems)


@pytest.mark.parametrize("dense", [False, True])
def test_extreme_scales(dense):
    data = pd.read_csv(GOLDEN / "scales.csv")
    base = XtX.from_array(data[["x"]].to_numpy()) if dense else design_matrix("0 + x", data)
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
        q = XtX.qr(design_matrix("0 + x", pd.DataFrame({"x": [x] * 4})))
        np.testing.assert_allclose(q.coef([y] * 4), [coef], atol=0, rtol=1e-12)
        D = design_matrix("0 + x + z", pd.DataFrame({"x": [1., 0.], "z": [1., delta]}))
        assert XtX.qr(D).rank == rank


def test_grouped_gram_boundaries():
    for n, p, width in pd.read_csv(GOLDEN / "gram.csv").itertuples(index=False, name=None):
        levels = np.arange(n) % p
        D = design_matrix("0 + f", pd.DataFrame({"f": pd.Categorical(np.tile(levels, 2))}))
        actual = D[:, :width].crossprod(by=np.repeat([0, 1], n))
        expected = np.diag(np.bincount(levels)[:width])
        np.testing.assert_array_equal(actual, np.stack([expected, expected]))


def test_centered_and_repeated_columns():
    d = pd.read_csv(GOLDEN / "selected.csv")
    D = design_matrix("1 + x", d)
    q = XtX.qr(D)
    np.testing.assert_allclose(q.coef(3 * d.x - 2), [-2., 3.], atol=1e-7, rtol=0)
    J = D * d.s.to_numpy() - D * d.t.to_numpy()
    V = np.array([[1e16, 1.], [-1e16, 1.]])
    np.testing.assert_array_equal(quadratic_diagonal(J[:, [0, 0]], V), d.quad)
