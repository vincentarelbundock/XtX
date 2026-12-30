"""Randomized differential tests (xtx#71m3): every representation of a design against a dense reference.

Each seed draws a data set and a design, computes the products of the design in several forms (compact, dense, scaled
rows, some rows, some columns, a difference of two designs, a table in DuckDB or SQLite) and compares them with NumPy
on the dense matrix. The designs come from

- a formula (``Case``): the reference is formulaic's own matrix. The data have dtypes int8/int32/bool/float32/float64,
  factors with an unused or a single level, contrasts of any values, levels with accents or quotes, missing values,
  magnitudes from 1e-150 to 1e150, repeated rows, repeated labels of rows, and collinear columns;
- ``from_blocks()`` (``Blocks``): the intercept anywhere, twice or absent, codes of any integer type;
- badly conditioned columns (``Hard``): powers, nearly collinear variables, times in seconds, units from 1e-4 to
  1e12. ``qr()`` is held to a Householder QR and to the rule of ``lm()`` for the rank;
- rare sizes (``Rare``): thousands of levels, interactions of about 30 variables, rows at the edge of a block.

Other tests compare several operations in one ``design_fuse()`` block with the same calls one by one, change a table
after the design was made (an error or the right number, never another number), and use two designs of one connection
in two threads.

``XTX_TESTS=full`` runs more seeds, and ``XTX_SEEDS=1000:3000`` those that you choose.

Tolerances.  A product is a sum; its rounding error is bounded by a multiple of eps times the same sum of absolute
values (the condition number of a sum is sum|t| / |sum t|).  Each entry is held to ``TOL * ref_abs`` where
``ref_abs`` is the product of the absolute values (|X|' |W| |X| for X'WX, ...), and ``TOL = 64 (n + p) eps``.  For a
combination the bound uses |X1| + |X0|, the entries that are added.  Results of ``qr()`` have a bound proportional to
the condition number of the columns scaled to one norm.  NaN and +-Inf must be where the dense products have them.

On a failure the message gives the seed, the representation, the operation, and a case reduced to a few rows.
"""

import contextvars
import os
import re
import sqlite3
import threading
import warnings
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest
from formulaic import model_matrix
from formulaic.errors import FormulaicError
from scipy import sparse

import XtX
from _frames import design_matrix, moments
from XtX import gram_diagonal, quadratic_diagonal

EPS = np.finfo(float).eps


def seeds(fast, full):
    """The first `fast` seeds, or `full` with XTX_TESTS=full, or those that XTX_SEEDS names as first:last."""
    if os.environ.get("XTX_SEEDS"):
        return range(*map(int, os.environ["XTX_SEEDS"].split(":")))
    return range(full if os.environ.get("XTX_TESTS") == "full" else fast)


# ---------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------

def mm(A, B):
    """A @ B without BLAS (BLAS may skip zeros of the operand, and 0 * Inf must give NaN as in the dense
    matrix)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    vec = B.ndim == 1
    if vec:
        B = B[:, None]
    with np.errstate(all="ignore"):
        if A.size * B.shape[1] > 1e8 and np.isfinite(A).all() and np.isfinite(B).all():  # (thousands of columns)
            out = sparse.csr_array(A) @ B
        else:
            out = (A[:, :, None] * B[None, :, :]).sum(axis=1)
    return out[:, 0] if vec else out


def close(got, ref, ref_abs, tol, what=""):
    got, ref, ref_abs = (np.asarray(a, dtype=float) for a in (got, ref, ref_abs))
    assert got.shape == ref.shape, f"{what}: shape {got.shape} != {ref.shape}"
    for f, name in ((np.isnan, "NaN"), (np.isposinf, "+Inf"), (np.isneginf, "-Inf")):
        bad = f(got) != f(ref)
        assert not bad.any(), f"{what}: {name} pattern differs at {np.argwhere(bad)[:3].tolist()}"
    ok = np.isfinite(ref)
    with np.errstate(all="ignore"):
        err = np.abs(got[ok] - ref[ok])
        bound = tol * ref_abs[ok] + 1e-300
    if err.size and not np.all(err <= bound):
        k = int(np.argmax(err / bound))
        raise AssertionError(f"{what}: error {err[k]:.3g} > bound {bound[k]:.3g} (got {got[ok][k]!r}, "
                             f"reference {ref[ok][k]!r})")


def tolerance(X):
    return 64 * (sum(X.shape) + 1) * EPS


class Fit:
    """Least squares by Householder QR, of the columns that lm() keeps: those whose residual on the kept columns before
    them is at least 1e-7 times their norm."""

    def __init__(self, X):
        n, p = X.shape
        with np.errstate(all="ignore"):
            norm, zero = np.sqrt((X * X).sum(0)), ~X.any(0)
        # (not when the squares of the entries overflow or underflow, or when the design has too few rows)
        self.ok = bool(n > p > 0 and np.all(zero | ((norm > 1e-140) & (norm < 1e140))) and not zero.all())
        if not self.ok:
            return
        self.norm = np.where(norm == 0, 1, norm)
        Z = X / self.norm
        self.keep, ratios = [], []
        for j in range(p):
            v = Z[:, j]
            for _ in range(2 if self.keep else 0):
                Q = np.linalg.qr(Z[:, self.keep])[0]
                v = v - Q @ (Q.T @ v)
            ratios.append(np.linalg.norm(v))
            if ratios[-1] >= 1e-7:
                self.keep.append(j)
        self.sure = not any(0.5e-7 < r < 2e-7 for r in ratios)  # (rounding does not change the decision)
        self.Q, self.R = np.linalg.qr(Z[:, self.keep])
        s = np.linalg.svd(self.R, compute_uv=False)
        self.kappa = s[0] / s[-1]
        self.inverse = np.linalg.inv(self.R) / self.norm[self.keep][:, None]

    def covariance(self, p):
        """The inverse of X'X, with zeros for the columns that are not kept."""
        V = np.zeros((p, p))
        V[np.ix_(self.keep, self.keep)] = self.inverse @ self.inverse.T
        return V

    def check(self, q, X, y, coef, fitted):
        """The rank, the coefficients, the fitted values and the standard errors of a fit of `y` by qr()."""
        assert q.rank == len(self.keep), f"qr rank: {q.rank} != {len(self.keep)}"
        assert sorted(q.pivot[:q.rank]) == self.keep, f"qr pivot: {q.pivot[:q.rank]} != {self.keep}"
        bound = 1e4 * self.kappa * EPS * max(np.linalg.norm(y), 1)
        ref = self.Q @ (self.Q.T @ y)
        assert np.array_equal(np.flatnonzero(~np.isnan(coef)), self.keep), f"qr coef: {coef}"
        for what, value in (("fitted", fitted), ("coef", X[:, self.keep] @ coef[self.keep])):
            err = np.abs(np.asarray(value) - ref).max()
            assert err <= bound, f"qr {what}: error {err:.3g} > {bound:.3g} (kappa {self.kappa:.3g})"
        se = np.linalg.norm(np.linalg.inv(np.asarray(q.R())[:q.rank, :q.rank]), axis=1)[np.argsort(q.pivot[:q.rank])]
        err = np.abs(se / np.linalg.norm(self.inverse, axis=1) - 1).max()
        assert err <= 1e-6 + 1e4 * self.kappa * EPS, f"qr standard errors: relative error {err:.3g} (kappa {self.kappa:.3g})"


# ---------------------------------------------------------------------------
# Random cases
# ---------------------------------------------------------------------------

KDTYPES = ["float64", "float32", "int8", "int32", "bool"]
LEVELS = [list("abcd"), list("abcd"), ["Québec", "Zoë", "l'Île", "été"], ["10%s", "a%%b", 'q"\\`', "a b"],
          ["", " ", "A", "a"], ["1", "2", "10", "NA"]]
CODES = np.array([5, 2**60, 2**60 + 1, 2**63, 2**63 + 1], dtype=np.uint64)  # (some are one number in float64)
GROUPS = [np.arange(3), np.array([-1, 2**53, 2**53 + 1]), np.array(["Montréal", "Zürich", "été"]),
          np.array([-0.5, 0.0, 1e300]), np.array(["2020-01-01", "2020-01-02", "2021-01-01"], dtype="datetime64[ns]"),
          np.array([5, 2**63, 2**63 + 1], dtype=np.uint64)]


def make_data(rng, n):
    """A data frame: y, x, x2 (= 2 x: collinear), z (> 0), k (a random dtype), f (factor with an unused level),
    g (factor), h (one level), c and u (codes for from_blocks()), w (weights), id."""
    m = int(rng.integers(4, n + 1)) if rng.random() < 0.4 else n  # few distinct rows: repeated rows
    kdt = str(rng.choice(KDTYPES))
    mag = float(rng.choice([1.0, 1.0, 1.0, 1e-150, 1e150, 1e8]))
    mag_rows = rng.random() < 0.5  # the magnitude on a few rows only, or on the whole column
    x = np.round(rng.normal(size=m), 3)
    if mag != 1.0:
        if mag_rows:
            x[rng.choice(m, max(1, m // 10), replace=False)] *= mag
        else:
            x = x * mag
    if kdt == "bool":
        k = rng.random(m) < 0.5
    elif kdt.startswith("int"):
        k = rng.integers(-100, 101, m).astype(kdt)
    else:
        k = np.round(rng.normal(size=m) * 10, 2).astype(kdt)
    flev = LEVELS[rng.integers(len(LEVELS))]
    f = pd.Categorical(rng.choice(np.array(flev[:3], dtype=object), m), categories=flev)  # the last one unused
    d = pd.DataFrame({
        "y": rng.normal(size=m), "x": x, "x2": 2 * x, "z": np.round(rng.uniform(0.5, 3, m), 3), "k": k, "f": f,
        "g": rng.choice(["u", "v", "w"], m), "h": ["one"] * m, "w": rng.uniform(0.0, 2.0, m),
        "gb": rng.integers(0, 3, m), "c": rng.integers(0, 4, m).astype(rng.choice(["int8", "uint16", "int64", "uint64"])),
        "u": rng.choice(CODES, m),
    })
    d.loc[rng.random(m) < 0.15, "w"] = 0.0
    if m < n:
        d = d.iloc[rng.integers(0, m, n)].reset_index(drop=True)
    d["id"] = np.arange(n)
    return d, dict(kdt=kdt, mag=mag, mag_rows=mag_rows, m=m)


def change(data, rng):
    """New values for some of the variables. The others keep theirs: their terms cancel in the difference of designs."""
    d = data.copy()
    names = [v for v in d if v not in ("y", "w", "id", "gb", "h")]
    for v, how in zip(names, rng.integers(0, 7, len(names))):
        ok = d[v].notna().to_numpy()
        if how == 0 and d[v].dtype == np.float64:
            d[v] = d[v] + 1.0
        elif how == 1 and d[v].dtype == np.float64:
            d[v] = d[v] * 1.5
        elif how in (2, 3) and ok.any():  # one value for all the rows, or the same values in another order
            rows = np.flatnonzero(ok)
            new = np.arange(len(d))
            new[rows] = rows[0] if how == 2 else rng.permutation(rows)
            d[v] = d[v].iloc[new].set_axis(d.index)
    return d


ATOMS = ["x", "f", "k", "f:x", "f:k", "k:x", "np.log(z)", "I(x ** 2)", "f:g", "x:z", "h", "x2", "g", "poly(z, 2)",
         "f * np.log(z)", "abs(x)", "C(f, contr.sum)", "C(g, contr.helmert):x", "C(f, contr.poly)",
         "C(f, contr.custom([[0, 2], [0.5, 0], [0, 0], [1, -1]]))", "C(h, contr.custom([[2.5]]))",
         "C(h, contr.custom([[0.5, -1]])):x"]
REMOTE_ATOMS = ["x", "f", "k", "f:x", "k:x", "np.log(z)", "I(x ** 2)", "f:g", "x:z", "x2", "g", "abs(x)",
                "np.sqrt(z)", "f * np.log(z)", "C(gb)", "C(gb):x"]


def make_formula(rng, atoms, info):
    pool = list(atoms)
    if info["mag"] >= 1e8:  # (x^2 and x:x2 would overflow the products)
        pool = [a for a in pool if a not in ("I(x ** 2)",)]
    terms = list(rng.choice(pool, int(rng.integers(1, 5)), replace=False))
    if info["mag"] >= 1e8 and "x" in " ".join(terms) and "x2" in terms:
        terms.remove("x2")
    f = "y ~ " + " + ".join(terms or ["x"])
    return f.replace("y ~ ", "y ~ 0 + ") if rng.random() < 0.2 else f


def plain(d):
    """The data with narrow numeric dtypes widened to float64 (XtX multiplies the variables of an interaction in
    float64, deliberately; see XtX.FormulaicMaterializer) and rows without labels (formulaic drops the rows with
    missing values by label, hence too many of them when some are equal)."""
    d = d.reset_index(drop=True)
    if d["k"].dtype != bool:
        d["k"] = d["k"].astype(np.float64)
    return d


def reference(formula, data, na="drop", full_rank=True):
    """formulaic's matrix, from a formula or from the spec of another matrix."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if hasattr(formula, "get_model_matrix"):
            return formula.get_model_matrix(plain(data))
        out = model_matrix(formula, plain(data), na_action=na, ensure_full_rank=full_rank)
    return getattr(out, "rhs", out)


class Case:
    """A design from a formula."""

    def __init__(self, seed, remote=False):
        rng = np.random.default_rng(seed)
        self.seed, self.remote, self.na = seed, remote, "drop"
        n = int(rng.integers(40, 160 if remote else 100))
        self.data, self.info = make_data(rng, n)
        self.formula = make_formula(rng, REMOTE_ATOMS if remote else ATOMS, self.info)
        self.full_rank = rng.random() > 0.15
        if rng.random() < 0.4:
            d = self.data
            miss = rng.random(n) < 0.08
            if not remote and rng.random() < 0.5:
                self.na = "ignore"  # NaN and Inf stay in the matrix
                d.loc[miss, "x"] = np.nan
                d.loc[rng.random(n) < 0.03, "x"] = np.inf
                d["x2"] = 2 * d["x"]
            else:
                d.loc[miss, "x"] = np.nan
                d.loc[rng.random(n) < 0.05, "g" if remote else "f"] = None
        self.nan_weights = rng.random() < 0.15
        if not remote and rng.random() < 0.3:
            self.data.index = rng.integers(0, n, n)  # (labels that repeat)

    def describe(self, data=None):
        d = self.data if data is None else data
        return (f"{type(self).__name__}({self.seed}, {self.remote}) {self.what()} info={self.info}\n"
                f"data={d.to_dict('list')!r} index={d.index.tolist()}")

    def what(self):
        return f"formula={self.formula!r} na_action={self.na!r} ensure_full_rank={self.full_rank}"

    def build(self, data):
        """The design, its dense matrix, and the function that gives both for other data."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            D = design_matrix(self.formula, data, na_action=self.na, ensure_full_rank=self.full_rank)
        R = reference(self.formula, data, self.na, self.full_rank)
        assert D.columns == list(R.columns)

        def new(d):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return design_matrix(D, d), dense(reference(R.model_spec, d))

        return D, dense(R), new


def dense(R):
    return np.asarray(R.to_numpy(), dtype=float)


class Blocks(Case):
    """A design from from_blocks()."""

    def __init__(self, seed):
        rng = np.random.default_rng([seed, 1])
        self.seed, self.remote, self.na, self.full_rank = seed, False, "drop", True
        self.data, self.info = make_data(rng, int(rng.integers(20, 80)))
        self.nan_weights = False
        code = str(rng.choice(["c", "u"]))
        kinds = [(), (), ("x",), (code,), (code, "x")] if rng.random() < 0.6 else \
            [(), ("x",), ("z", "k"), ("c",), ("u",), ("c", "x"), ("u", "z"), ("c", "x", "z")]
        self.blocks = []
        for i in rng.permutation(len(kinds))[:rng.integers(1, 6)]:
            code, values = [v for v in kinds[i] if v in "cu"], [v for v in kinds[i] if v not in "cu"]
            levels = CODES.tolist() if code == ["u"] else range(4 if code else 1)
            width = max(len(values), 1)
            positions = [lv * width + j for lv in levels for j in range(width) if lv < 2**62 or width == 1]
            some = np.sort(rng.permutation(len(positions))[:rng.integers(1, len(positions) + 1)])
            self.blocks.append((code, values, [positions[j] for j in some]))

    def what(self):
        return f"blocks={self.blocks}"

    def build(self, data):
        def new(d):
            blocks, columns = [], []
            for i, (code, values, positions) in enumerate(self.blocks):
                blocks.append(dict(names=[f"b{i}[{j}]" for j in positions], positions=positions,
                                   **{"codes": d[v].to_numpy() for v in code}, values=[d[v].to_numpy() for v in values]))
                width = max(len(values), 1)
                for j in positions:
                    column = d[values[j % width]].to_numpy(dtype=float) if values else np.ones(len(d))
                    columns.append(column * [int(c) == j // width for c in d[code[0]]] if code else column)
            return XtX.from_blocks(blocks, n=len(d)), np.column_stack(columns)

        return *new(data), new


class Hard(Case):
    """Badly conditioned columns: qr(), the rank and quadratic_diagonal() lose digits first."""

    def __init__(self, seed, remote=False):
        super().__init__(seed, remote)
        rng = np.random.default_rng([seed, 2])
        n = int(rng.integers(40, 100))
        self.data, self.info = make_data(rng, n)
        self.na, self.full_rank, self.nan_weights = "drop", True, False
        normal, kind = rng.normal(size=(n, 7)), str(rng.choice(["powers", "near", "units", "time"]))
        if kind == "powers":
            a, b = [(0, 1), (1, 2), (3, 4), (-9, -3), (18, 80), (1990, 2020)][rng.integers(6)]
            v = np.column_stack([rng.uniform(a, b, n)] * 7) ** np.arange(1, 8)
        elif kind == "near":
            v = normal.copy()
            v[:, 1] = v[:, 0] + 10.0 ** -rng.uniform(1, 13) * v[:, 1]
            if rng.random() < 0.5:
                v[:, 2] = v[:, 0] - v[:, 1]
            v += rng.choice([0, 0, 100])
        elif kind == "units":
            v = normal * 10.0 ** rng.uniform(-4, 12, 7)
        else:
            v = np.column_stack([1.7e9 + 60 * rng.permutation(n), normal[:, 1:]])
            v[:, 2] = v[:, 0] * v[:, 1]
        self.info = dict(kind=kind)
        for j in range(7):
            self.data[f"v{j}"] = v[:, j]
        others = rng.choice(["f", "g", "f:v1", "z"], rng.integers(0, 3), replace=False)
        self.formula = "y ~ " + " + ".join([f"v{j}" for j in range(rng.integers(2, 8))] + list(others))


class Rare(Case):
    """Sizes that few designs have. The core keeps the rows in blocks of 2048, adds the numbers of 8192 rows in each
    thread, takes 32 variables in a term, and has a bound on its tables, which about 2,900 levels exceed."""

    def __init__(self, seed):
        super().__init__(seed)
        rng = np.random.default_rng([seed, 3])
        kind = "levels" if seed % 10 == 9 else ["edge", "edge", "variables"][seed % 3]
        n = {"edge": int(rng.choice([1, 2, 2047, 2048, 2049, 4096, 4097, 8193])), "variables": 60, "levels": 3300}[kind]
        self.data, self.info = make_data(rng, max(n, 8))
        self.data, self.na, self.nan_weights = self.data[:n], "drop", False
        self.info["kind"] = kind
        if kind == "edge":
            self.formula = make_formula(rng, [a for a in ATOMS if "poly" not in a], self.info)
        elif kind == "variables":
            v = [f"v{j}" for j in range(rng.integers(29, 32))]
            self.data[v] = rng.normal(1, 0.1, (n, len(v)))
            self.formula = "y ~ x + f + " + ":".join(v)
        else:
            levels = np.char.add("é", np.arange(3000).astype(str))
            self.data["f"] = pd.Categorical(rng.permutation(np.r_[levels, rng.choice(levels, n - 3000)]))
            self.formula = str(rng.choice(["y ~ f + z", "y ~ 0 + z + f + g", "y ~ f:z + g"]))


# ---------------------------------------------------------------------------
# Representations in memory: (object, dense reference, |entries| for the bound)
# ---------------------------------------------------------------------------

def representations(case, data):
    def rng(j):  # (one stream per representation, so that a reduced case keeps the others' draws)
        return np.random.default_rng([case.seed, 1000 + j])

    def scale(r):
        s = np.round(r.normal(size=n), 2)
        s[r.random(n) < 0.1] = 0.0
        return s

    D, X, new = case.build(data)
    n, p = X.shape
    out = {"structured": (D, X), "dense": (XtX.from_array(np.asfortranarray(X.copy())), X)}
    s = scale(rng(1))
    with np.errstate(all="ignore"):
        Xs = s[:, None] * X
    out["scaled"] = (s * D, Xs)
    rows = rng(2).integers(0, n, max(1, n - 3)) if n else np.zeros(0, dtype=int)
    out["rows"] = (D[rows], X[rows])
    out["scaled_rows"] = ((s * D)[rows], Xs[rows])
    r = rng(3)
    cols = r.choice(p, int(r.integers(1, p + 2)), replace=True) if p else np.zeros(0, dtype=int)
    out["cols"] = (D[:, cols], X[:, cols])
    out = {k: (obj, M, np.abs(M)) for k, (obj, M) in out.items()}
    # Two designs of the same rows: some variables change in one, in both, or in neither.
    r = rng(4)
    (D1, X1), (D0, X0) = new(change(data, r)), new(change(data, r))
    if X1.shape == X0.shape == (n, p):
        with np.errstate(all="ignore"):
            out["difference"] = (D1 - D0, X1 - X0, np.abs(X1) + np.abs(X0))
            pair = []
            for obj, M in ((D1, X1), (D0, X0)):
                s = [1.0, -2.0, scale(r)][r.integers(3)]
                pair.append((s * obj, np.reshape(s, (-1, 1)) * M))
            (D1, X1), (D0, X0) = pair
            J = D1 - D0
            both = (J, X1 - X0, np.abs(X1) + np.abs(X0))
            out["difference_scaled"] = both
            out["difference_cols"] = (J[:, cols], both[1][:, cols], both[2][:, cols])
            out["difference_rows"] = (J[rows], both[1][rows], both[2][rows])
    return out


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------

def operations(case, obj, X, A):
    """(name, thunk) pairs; each thunk raises AssertionError on a mismatch."""
    n, p = X.shape
    rng = np.random.default_rng([case.seed, 2000])
    rp = np.random.default_rng([case.seed, 2001])  # (draws of size p: kept by a reduced case)
    tol = tolerance(X)
    b = np.round(rp.normal(size=p), 3)
    B = np.round(rp.normal(size=(p, 2)), 3)
    y = np.round(rng.normal(size=n), 3)
    Y = np.round(rng.normal(size=(n, 2)), 3)
    w = np.round(rng.uniform(0, 2, n), 3)
    w[rng.random(n) < 0.15] = 0.0
    if case.nan_weights and n:
        w[rng.integers(0, n)] = np.nan
    aw = np.abs(w)
    by = rng.integers(0, 3, n)
    r2 = np.random.default_rng([case.seed, 2002])
    keys = GROUPS[r2.integers(len(GROUPS))]  # (the labels of the groups, in increasing order)
    present = [g for g in range(3) if np.any(by == g)]
    labels, by = keys[present], keys[by]
    masks = [by == g for g in labels]
    sw = np.round(rng.normal(size=n), 3)

    def matmul():
        close(obj @ b, mm(X, b), mm(A, np.abs(b)), tol, "D @ b")
        close(obj @ B, mm(X, B), mm(A, np.abs(B)), tol, "D @ B")

    def tmatmul():
        close(obj.T @ y, mm(X.T, y), mm(A.T, np.abs(y)), tol, "D.T @ y")
        close(obj.T @ Y, mm(X.T, Y), mm(A.T, np.abs(Y)), tol, "D.T @ Y")

    def crossprod():
        with np.errstate(all="ignore"):
            close(obj.crossprod(), mm(X.T, X), mm(A.T, A), tol, "crossprod()")
            close(obj.crossprod(weights=w), mm(X.T, X * w[:, None]), mm(A.T, A * aw[:, None]), tol,
                  "crossprod(weights=)")

    def gram_blocks():
        # blocks X[:, I]' W X[:, J] (xtx#3d4a): through crossprod (its dispatch) and the selected-columns kernel
        # itself, and the blocks of the groups of `by` (xtx#qxxc)
        if not p:
            return
        from XtX._algebra import _gram_sel, _unsub

        rb = np.random.default_rng([case.seed, 2002])
        I = rb.choice(p, int(rb.integers(1, min(p, 50) + 2)), replace=True)
        J = rb.choice(p, int(rb.integers(1, min(p, 50) + 2)), replace=True)
        XI, XJ, AI, AJ = X[:, I], X[:, J], A[:, I], A[:, J]

        def sel(a, b):
            P, ca = _unsub(obj[:, a])
            _, cb = _unsub(obj[:, b])
            full = np.arange(P.p)
            return _gram_sel(P, full if ca is None else ca, None, full if cb is None else cb)

        with np.errstate(all="ignore"):
            close(obj[:, I].crossprod(), mm(XI.T, XI), mm(AI.T, AI), tol, "D[:, I].crossprod()")
            close(obj[:, I].crossprod(obj[:, J]), mm(XI.T, XJ), mm(AI.T, AJ), tol, "D[:, I].crossprod(D[:, J])")
            close(obj[:, I].T @ obj[:, J], mm(XI.T, XJ), mm(AI.T, AJ), tol, "D[:, I].T @ D[:, J]")
            close(obj[:, I].crossprod(obj[:, J], weights=w), mm(XI.T, XJ * w[:, None]), mm(AI.T, AJ * aw[:, None]),
                  tol, "D[:, I].crossprod(D[:, J], weights=)")
            close(sel(I, I), mm(XI.T, XI), mm(AI.T, AI), tol, "gram_sel(I)")
            close(sel(I, J), mm(XI.T, XJ), mm(AI.T, AJ), tol, "gram_sel(I, J)")
            if p < 500:
                got = obj.crossprod(weights=w, by=by)
                ref = np.stack([mm(X[m].T, X[m] * w[m, None]) for m in masks])
                ref_abs = np.stack([mm(A[m].T, A[m] * aw[m, None]) for m in masks])
                close(got, ref, ref_abs, tol, "crossprod(weights=, by=)")
            got = obj[:, I].crossprod(obj[:, J], by=by, groups=np.arange(len(masks))[::-1])
            ref = np.stack([mm(XI[m].T, XJ[m]) for m in masks[::-1]])
            ref_abs = np.stack([mm(AI[m].T, AJ[m]) for m in masks[::-1]])
            close(got, ref, ref_abs, tol, "D[:, I].crossprod(D[:, J], by=, groups=)")

    def sums():
        with np.errstate(all="ignore"):
            close(obj.sum(), X.sum(0), A.sum(0), tol, "sum()")
            close(obj.sum(axis=1), X.sum(1), A.sum(1), tol, "sum(axis=1)")
            close(obj.sum(weights=w), mm(X.T, w), mm(A.T, aw), tol, "sum(weights=)")
            if n:
                close(obj.mean(), X.mean(0), A.mean(0), tol, "mean()")
                tw = w.sum()
                close(obj.mean(weights=w), mm(X.T, w) / tw, mm(A.T, aw) / abs(tw), tol * 4, "mean(weights=)")

    def quad():
        U = np.round(rp.normal(size=(p, 3)), 3)
        forms = {"quadratic_diagonal": U @ U.T + np.diag(rp.uniform(size=p)),
                 "quadratic_diagonal (not symmetric)": U @ np.round(rp.normal(size=(3, p)), 3)}
        fit = Fit(X) if p < 500 and np.isfinite(X).all() else None
        if fit is not None and fit.ok:
            forms["quadratic_diagonal (covariance)"] = fit.covariance(p)
        with np.errstate(all="ignore"):
            for what, V in forms.items():
                close(quadratic_diagonal(obj, V), (mm(X, V) * X).sum(1), (mm(A, np.abs(V)) * A).sum(1), tol * 4, what)

    def gram_diag():
        with np.errstate(all="ignore"):
            close(gram_diagonal(obj), (X * X).sum(0), (A * A).sum(0), tol, "gram_diagonal()")
            close(gram_diagonal(obj, weights=w), (X * (w[:, None] * X)).sum(0), (A * (aw[:, None] * A)).sum(0),
                  tol, "gram_diagonal(weights=)")
            close(gram_diagonal(obj, weights=sw), (X * (sw[:, None] * X)).sum(0),
                  (A * (np.abs(sw)[:, None] * A)).sum(0), tol, "gram_diagonal(signed weights)")

    def operator():
        if n and p and np.isfinite(X).all() and np.isfinite(w).all():  # (otherwise an error)
            close(XtX.gram_operator(obj, weights=w).mult(b), mm(X.T, w * mm(X, b)), mm(A.T, aw * mm(A, np.abs(b))),
                  tol * 4, "gram_operator(weights=).mult(b)")

    def statistic():
        with np.errstate(all="ignore"):
            S = np.stack([mm(X[m].T, w[m]) for m in masks])
            Sa = np.stack([mm(A[m].T, aw[m]) for m in masks])
            got = XtX.design_statistic(obj, "sum", by=by, weights=w)
            assert np.array_equal(np.asarray(got.index), labels), f"design_statistic groups: {list(got.index)}"
            close(got.to_numpy(), S, Sa, tol, "design_statistic(sum, by)")
            tot = np.array([w[m].sum() for m in masks])
            got = XtX.design_statistic(obj, "mean", by=by, weights=w)
            close(got.to_numpy(), S / tot[:, None], Sa / np.abs(tot[:, None]), tol * 4, "design_statistic(mean, by)")

    def moments_():
        if not (n and p and np.all(np.isfinite(X)) and np.all(np.isfinite(w))):  # (an error)
            return
        with np.errstate(all="ignore"):
            m = moments(obj, y, weights=w)
            close(m["xtx"], mm(X.T, X * w[:, None]), mm(A.T, A * aw[:, None]), tol, "moments xtx")
            close(m["xty"], mm(X.T, w * y), mm(A.T, np.abs(w * y)), tol, "moments xty")
            close(m["yty"], np.sum(w * y * y), np.sum(aw * y * y), tol, "moments yty")

    def finite():
        with np.errstate(all="ignore"):
            assert XtX.design_finite(obj) == bool(np.all(np.isfinite(X))), "design_finite"

    def dense():
        got = np.asarray(obj, dtype=float)
        assert got.shape == X.shape and np.array_equal(got, X, equal_nan=True), "np.asarray(D) != reference"
        if hasattr(obj, "to_sparse"):
            with np.errstate(all="ignore"):
                Sp = obj.to_sparse().toarray()
            assert np.array_equal(Sp, X, equal_nan=True), "to_sparse() != reference"

    def qr():
        if p > 500 or not np.isfinite(X).all():
            return
        fit = Fit(X)
        # (the entries of a difference can lose digits that decide the rank)
        with np.errstate(all="ignore"):
            if not fit.ok or not fit.sure or np.any(A.max(0) > 1e3 * np.abs(X).max(0)):
                return
        q = XtX.qr(obj)
        fit.check(q, X, y, q.coef(y), q.fitted(y))

    return [("matmul", matmul), ("tmatmul", tmatmul), ("crossprod", crossprod), ("gram_blocks", gram_blocks),
            ("sums", sums), ("quad", quad), ("gram_diag", gram_diag), ("operator", operator), ("statistic", statistic),
            ("moments", moments_), ("finite", finite), ("dense", dense), ("qr", qr)]


def refusals(case, data):
    """What has no right number is an error: a new level of a factor, and numbers where the first data had a factor."""
    if type(case) is not Case or case.na == "ignore":
        return
    D, X, new = case.build(data)
    kept = data[["x", "f"]].notna().all(axis=1).to_numpy()
    if not kept.any():
        return
    wrong = []
    for v in "fg":
        if not re.search(rf"\b{v}\b", case.formula):
            continue
        new = data[v].astype(object).to_numpy(copy=True)
        new[np.flatnonzero(kept)[-1]] = "new"
        for what, values in (("a new level", new), ("numbers", np.arange(len(data)) / 2)):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    design_matrix(D, data.assign(**{v: values}))
            except (ValueError, FormulaicError):
                continue
            wrong.append(f"{what} for the factor {v}")
    assert not wrong, f"no error for {', '.join(wrong)}"


# ---------------------------------------------------------------------------
# Failures, reduced to a few rows
# ---------------------------------------------------------------------------

def reduce_rows(fails, data, budget=150):
    """Drop chunks of rows while `fails(data)` stays true (a light ddmin); the smallest failing data."""
    chunk = max(1, len(data) // 2)
    while chunk >= 1 and budget > 0:
        i, shrunk = 0, False
        while i < len(data) and budget > 0:
            cand = data.iloc[np.r_[0:i, min(i + chunk, len(data)):len(data)]]
            budget -= 1
            if len(cand) and fails(cand):
                data, shrunk = cand, True
            else:
                i += chunk
        if not shrunk:
            chunk //= 2
    return data


def report(case, failures):
    """Fail with the first failures: (where, message, function of data that raises AssertionError again)."""
    lines = []
    for where, message, again in failures[:4]:
        def fails(d, again=again, what=message.split(":")[0]):
            try:
                again(d)
            except Exception as e:  # (the same failure: the same message up to its first colon)
                return what in (str(e).split(":")[0], type(e).__name__)
            return False

        lines.append(f"[{where}] {message}\n  reduced: {case.describe(reduce_rows(fails, case.data))}")
    pytest.fail(f"{len(failures)} failure(s), {case.describe().splitlines()[0]}\n" + "\n".join(lines), pytrace=False)


def check_case(case):
    failures = []

    def attempt(where, fun, again):
        try:
            with np.errstate(all="ignore"):
                fun()
        except AssertionError as e:
            failures.append((where, str(e).splitlines()[0], again))

    def run(rep, op):
        def again(d):
            reps = representations(case, d)
            if rep in reps:
                dict(operations(case, *reps[rep]))[op]()

        return again

    with np.errstate(all="ignore"):
        reps = representations(case, case.data)
    for rep, parts in reps.items():
        if parts[1].shape[1] > 500 and rep not in ("structured", "scaled", "difference"):
            continue
        for op, thunk in operations(case, *parts):
            attempt(f"{rep} / {op}", thunk, run(rep, op))
    attempt("refusals", lambda: refusals(case, case.data), lambda d: refusals(case, d))
    if failures:
        report(case, failures)


def test_quad_column_subset_infinite_entry():
    d = pd.DataFrame({"x": [np.inf, 1.0]})
    D = design_matrix("~ x", d, na_action="ignore")
    X = np.asarray(D)[:, [1]]
    with np.errstate(all="ignore"):
        ref = np.sum((X @ np.eye(1)) * X, axis=1)  # [inf, 1]
        got = quadratic_diagonal(D[:, [1]], np.eye(1))  # (was [nan, 1]: V padded with zeros)
    np.testing.assert_array_equal(got, ref)


@pytest.mark.xfail(raises=ValueError, strict=True, reason="a term has too many variables: R takes the dense matrix")
def test_interaction_of_32_variables():
    d = pd.DataFrame(np.full((3, 32), 2.0), columns=[f"v{j}" for j in range(32)])
    D = design_matrix("~ 0 + " + ":".join(d), d)
    np.testing.assert_array_equal(D.sum(), [3 * 2.0**32])


@pytest.mark.parametrize("seed", seeds(20, 250))
def test_formula(seed):
    check_case(Case(seed))


@pytest.mark.parametrize("seed", seeds(20, 250))
def test_blocks(seed):
    check_case(Blocks(seed))


@pytest.mark.parametrize("seed", seeds(15, 250))
def test_badly_conditioned(seed):
    check_case(Hard(seed))


@pytest.mark.parametrize("seed", seeds(4, 30))
def test_rare_sizes(seed):
    check_case(Rare(seed))


# ---------------------------------------------------------------------------
# Several operations in one design_fuse() block, against the same calls outside of it
# ---------------------------------------------------------------------------

# The steps of a random program: a name, how to write the step, the kinds of its arguments, the kind of its value (r: one
# number per row, p: one per column, m: p x p, x: anything else), and its function of a design D and the arguments.
# Steps with one name have different meanings, such as np.add.reduce() and np.add.accumulate(), or D.sum() and np.sum(D).
STEPS = [
    ("", "{D} @ {}", "p", "r", lambda D, b: D @ b),
    ("add", "{} + {}", "rr", "r", lambda D, a, b: a + b),
    ("", "{} - {}", "rr", "r", lambda D, a, b: a - b),
    ("multiply", "{} * {}", "rr", "r", lambda D, a, b: a * b),
    ("", "({} < {}) * 1.0", "rr", "r", lambda D, a, b: (a < b) * 1.0),
    ("", "np.tanh({})", "r", "r", lambda D, a: np.tanh(a)),
    ("", "1 / (1 + np.exp(-np.tanh({})))", "r", "r", lambda D, a: 1 / (1 + np.exp(-np.tanh(a)))),
    ("add", "np.add.accumulate({})", "r", "r", lambda D, a: np.add.accumulate(a)),
    ("add", "np.add.reduce({})", "r", "x", lambda D, a: np.add.reduce(a)),
    ("sum", "{}.sum()", "r", "x", lambda D, a: a.sum()),
    ("mean", "np.mean({})", "r", "x", lambda D, a: np.mean(a)),
    ("sum", "({} ** 2).sum()", "r", "x", lambda D, a: (a ** 2).sum()),
    ("multiply", "np.multiply.outer({}, {}[:3])", "rr", "x", lambda D, a, b: np.multiply.outer(a, b[:3])),
    ("", "{} @ {}", "rr", "x", lambda D, a, b: a @ b),
    ("", "{D}.T @ {}", "r", "p", lambda D, a: D.T @ a),
    ("crossprod", "{D}.crossprod()", "", "m", lambda D: D.crossprod()),
    ("crossprod", "{D}.crossprod(weights={})", "r", "m", lambda D, a: D.crossprod(weights=a)),
    ("crossprod", "{D}.T @ ({} * {D})", "r", "m", lambda D, a: D.T @ (a * D)),
    ("sum", "{D}.sum()", "", "p", lambda D: D.sum()),
    ("sum", "np.sum({D})", "", "x", lambda D: np.sum(D)),
    ("sum", "{D}.sum(weights={})", "r", "p", lambda D, a: D.sum(weights=a)),
    ("sum", "{D}.sum(axis=1)", "", "r", lambda D: D.sum(axis=1)),
    ("mean", "{D}.mean()", "", "p", lambda D: D.mean()),
    ("mean", "np.mean({D})", "", "x", lambda D: np.mean(D)),
    ("diagonal", "gram_diagonal({D}, weights={})", "r", "p", lambda D, a: gram_diagonal(D, weights=a)),
    ("diagonal", "quadratic_diagonal({D}, {})", "m", "r", lambda D, V: quadratic_diagonal(D, V)),
    ("diagonal", "quadratic_diagonal({D}, np.eye(p))", "", "r", lambda D: quadratic_diagonal(D, np.eye(D.shape[1]))),
    ("solve", "np.linalg.solve({D}.crossprod() + np.eye(p), {})", "p", "p",
     lambda D, b: np.linalg.solve(D.crossprod() + np.eye(D.shape[1]), b)),
    ("solve", "np.linalg.solve({D}.crossprod(weights={} ** 2) + np.eye(p), {})", "rp", "p",
     lambda D, a, b: np.linalg.solve(D.crossprod(weights=a ** 2) + np.eye(D.shape[1]), b)),
    ("transpose", "np.transpose({})", "m", "m", lambda D, V: np.transpose(V)),
    ("transpose", "np.transpose({}, (0, 1))", "m", "m", lambda D, V: np.transpose(V, (0, 1))),
    ("", "XtX.qr({D}).fitted({})", "r", "r", lambda D, a: XtX.qr(D).fitted(a)),
    ("group", "group sums of {}", "r", "x", lambda D, a: groups_of(D).T @ a),
    ("group", "group sums of {D}", "", "x", lambda D: groups_of(D).T @ D),
    ("group", "group means of {}", "r", "r", lambda D, a: groups_of(D) @ ((groups_of(D).T @ a) / groups_of(D).counts)),
    ("group", "group variances of {}", "r", "x", lambda D, a: XtX.design_statistic(a, "var", by=groups_of(D))),
]


def groups_of(D):
    return XtX.design_groups(D, np.arange(D.shape[0]) % 3)


class Program:
    """Random steps on the designs of a case."""

    def __init__(self, case):
        self.case, rng = case, np.random.default_rng([case.seed, 5])
        self.steps, self.labels, self.names, self.kinds = [], [], ["y", "w", "b", "c"], ["r", "r", "p", "p"]
        values = self.inputs(designs := self.designs(case.data))
        name, taken, which, args = "", "", "D", []
        for _ in range(rng.integers(4, 16)):
            again = [s for s in STEPS if s[0] == name != ""]
            if again and rng.random() < 0.5:  # (a step with the name of the last one, and its arguments if it can take them)
                name, label, takes, gives, fun = again[rng.integers(len(again))]
            else:
                name, label, takes, gives, fun = STEPS[rng.integers(len(STEPS))]
                which = str(rng.choice(list(designs)))
            options = [[i for i, k in enumerate(self.kinds) if k == t] for t in takes]
            if not all(options):
                continue
            if takes != taken:
                args = [o[-1] if rng.random() < 0.4 else int(rng.choice(o)) for o in options]
            taken = takes
            try:
                value = fun(designs[which], *[values[i] for i in args])
            except Exception:  # (not possible outside of a block either)
                continue
            if np.isfinite(np.asarray(value)).all() and np.abs(np.asarray(value)).max(initial=0) < 1e8:
                values.append(value)
                self.steps.append((fun, which, args))
                self.names.append(f"v{len(self.steps)}")
                self.kinds.append(gives)
                self.labels.append(f"{self.names[-1]} = " + label.format(*[self.names[i] for i in args], D=which))
        self.lift = rng.random() < 0.7  # (the inputs are part of the block)
        self.outputs = {i for i in range(4, len(values)) if rng.random() < 0.7}

    def designs(self, data):
        reps = representations(self.case, data)
        return {name: reps[k][0] for name, k in (("D", "structured"), ("S", "scaled"), ("J", "difference")) if k in reps}

    def inputs(self, designs):
        n, p = designs["D"].shape
        r = np.random.default_rng([self.case.seed, 6])
        b, c = r.normal(size=(2, p))
        return [r.normal(size=n), r.uniform(0.1, 1, n), b, c]

    def check(self, data, kept):
        """The outputs of the steps `kept` (numbers in self.names), inside a block and outside."""
        designs = self.designs(data)
        inputs = self.inputs(designs)

        def run(values):
            for i, (fun, which, args) in enumerate(self.steps, 4):
                values.append(fun(designs[which], *[values[j] for j in args]) if i in kept else None)
            return values

        one, wanted = run(list(inputs)), sorted(self.outputs & kept)
        with XtX.design_fuse() as out:
            values = run([out.input(v) for v in inputs] if self.lift else list(inputs))
            out.output(**{self.names[i]: values[i] for i in wanted})
        for i in wanted:
            a, b = np.asarray(one[i], dtype=float), np.asarray(out[self.names[i]], dtype=float)
            assert a.shape == b.shape, f"{self.names[i]}: shape {b.shape} in the block, {a.shape} outside"
            err = np.abs(a - b).max(initial=0)
            assert err <= 1e-7 * (1 + np.abs(a).max(initial=0)), f"{self.names[i]}: error {err:.3g} in the block"

    def without(self, kept, i):
        """The steps `kept` without the step i and those that use its value."""
        gone = {i}
        for j in sorted(kept):
            if gone & set(self.steps[j - 4][2]):
                gone.add(j)
        return kept - gone

    def text(self, kept):
        outputs = ", ".join(self.names[i] for i in sorted(self.outputs & set(kept)))
        return "; ".join(self.labels[i - 4] for i in sorted(kept)) + f"; output {outputs}" + ("; y, w, b, c by out.input()" if self.lift else "")


@pytest.mark.parametrize("seed", seeds(40, 250))
def test_fused_operations(seed):
    case = Blocks(seed) if seed % 2 else Case(seed)
    if case.info["mag"] != 1 or case.na == "ignore":  # (the test of the products has them)
        case.data["x"], case.na = np.random.default_rng(seed).normal(size=len(case.data)), "drop"
    with np.errstate(all="ignore"):
        program = Program(case)
        kept = set(range(4, len(program.names)))

        def failure(kept):
            try:
                program.check(case.data, kept)
            except Exception as e:  # noqa: BLE001 (each step works outside of the block)
                return f"{type(e).__name__}: {e}"

        if failure(kept):
            for i in sorted(kept, reverse=True):
                if i in kept and failure(fewer := program.without(kept, i)):
                    kept = fewer
            report(case, [(f"block: {program.text(kept)}", failure(kept), lambda data: program.check(data, kept))])


# ---------------------------------------------------------------------------
# Remote designs, on DuckDB and SQLite: plain, scaled, filtered
# ---------------------------------------------------------------------------

@contextmanager
def database(kind, data):
    """A connection with the data in the table d, a function that runs a statement, and one that reads the table."""
    data = data.drop(columns=["c", "u"])  # (the unsigned codes of from_blocks())
    data["key"] = np.array([5, 2**60, 2**60 + 1])[data["gb"].to_numpy()]
    if kind == "duckdb":
        con = pytest.importorskip("duckdb").connect(config={"threads": 1, "async_threads": 1})
        con.register("__t", data)
        con.execute("CREATE TABLE d AS SELECT * FROM __t")
        con.unregister("__t")
    else:
        con = sqlite3.connect(":memory:")
        data.to_sql("d", con, index=False)

    def read():
        sql = "SELECT * FROM d ORDER BY id"
        return con.execute(sql).df() if kind == "duckdb" else pd.read_sql(sql, con)

    try:
        yield con, con.execute, read
    finally:
        con.close()


def by_id(column, rows):
    """The values of a remote column in the order of `rows`."""
    values = column.to_frame(keep="id").set_index("id")
    assert sorted(values.index) == sorted(rows["id"]), f"the rows {sorted(values.index)}, and not {sorted(rows['id'])}"
    return values.loc[rows["id"]].to_numpy(dtype=float)[:, 0]


def requests(mode, D, X, rows):
    """Operations on a remote design D, whose dense matrix is X and whose data are `rows`: the name of each, a function
    that asks for its value, one that checks the value, and whether design_fuse() can take it."""
    obj = D
    if mode == "scaled":
        obj, X = D.column("z - 1.5") * D, (rows["z"].to_numpy() - 1.5)[:, None] * X
    elif mode == "filtered":
        keep = (rows["z"] > 1.2).to_numpy()
        obj, X, rows = D.filter(D.column("z") > 1.2), X[keep], rows[keep].reset_index(drop=True)
    A, (n, p), tol, out = np.abs(X), X.shape, tolerance(X), []
    w, y = rows["w"].to_numpy(dtype=float), rows["y"].to_numpy(dtype=float)
    aw, ay, b = np.abs(w), np.abs(y), np.linspace(-1, 1, p)

    def add(what, ask, ref, ref_abs):
        out.append((what, ask, lambda v: close(v, ref, ref_abs, tol, what), True))

    def add_rows(what, ask, ref, ref_abs):
        out.append((what, ask, lambda v: close(by_id(v, rows), ref, ref_abs, tol * p, what), False))

    def add_groups(by):
        labels = sorted(rows[by].unique())
        what, masks = f"design_statistic(sum, by={by})", [(rows[by] == v).to_numpy() for v in labels]
        S, Sa = (np.reshape([mm(M[m].T, v[m]) for m in masks], (-1, p)) for M, v in ((X, w), (A, aw)))

        def check(v):
            assert list(v.index) == labels, f"{what}: groups {list(v.index)} != {labels}"
            close(v.to_numpy(), S, Sa, tol, what)

        out.append((what, lambda: XtX.design_statistic(obj, "sum", by=by, weights="w"), check, True))

    with np.errstate(all="ignore"):
        add("crossprod()", lambda: obj.crossprod(), mm(X.T, X), mm(A.T, A))
        add("crossprod(weights=)", lambda: obj.crossprod(weights="w"), mm(X.T, X * w[:, None]), mm(A.T, A * aw[:, None]))
        add("D.T @ y", lambda: obj.T @ "y", mm(X.T, y), mm(A.T, ay))
        add("D.T @ (w * y)", lambda: obj.T @ (obj.column("w") * obj.column("y")), mm(X.T, w * y), mm(A.T, aw * ay))
        add("sum()", lambda: obj.sum(), X.sum(0), A.sum(0))
        add("sum(weights=)", lambda: obj.sum(weights="w"), mm(X.T, w), mm(A.T, aw))
        add("gram_diagonal()", lambda: gram_diagonal(obj), (X * X).sum(0), (A * A).sum(0))
        add("gram_diagonal(weights=)", lambda: gram_diagonal(obj, weights="w"), (X * X * w[:, None]).sum(0),
            (A * A * aw[:, None]).sum(0))
        if mode != "scaled":  # (not available on a scaled remote design: NotImplementedError)
            for by in ("gb", "key", "f"):
                add_groups(by)
        if n == 0:
            return out
        add("mean()", lambda: obj.mean(), X.mean(0), A.mean(0))
        add_rows("D @ b", lambda: obj @ b, mm(X, b), mm(A, np.abs(b)))
        forms, fit = {"": np.eye(p) * 0.5 + 0.1}, Fit(X)
        forms[" (not symmetric)"] = forms[""] + 0.05 * np.subtract.outer(np.arange(p), np.arange(p))
        if fit.ok:
            forms[" (covariance)"] = fit.covariance(p)
        unit = 1 / np.clip(A.max(0), 1e-100, 1e100)
        forms[" (of the units of X)"] = np.random.default_rng([n, p]).normal(size=(p, p)) * unit * unit[:, None]
        for what, V in forms.items():
            add_rows("quadratic_diagonal" + what, lambda V=V: quadratic_diagonal(obj, V), (mm(X, V) * X).sum(1),
                     (mm(A, np.abs(V)) * A).sum(1))
        if mode != "scaled":
            add("((y - D @ b) ** 2).sum()", lambda: ((obj.column("y") - obj @ b) ** 2).sum(),
                ((y - mm(X, b)) ** 2).sum(), ((ay + mm(A, np.abs(b))) ** 2).sum())
            if fit.ok and fit.sure:
                out.append(("qr", lambda: XtX.qr(obj),
                            lambda q: fit.check(q, X, y, q.coef("y"), by_id(q.fitted("y"), rows)), False))
    return out


def remote_design(case, con, kind):
    """The remote design of a case: on the name of its table, or on a relation of DuckDB."""
    if kind == "duckdb" and case.seed % 2:
        return design_matrix(case.formula, con.table("d"), ensure_full_rank=case.full_rank)
    return design_matrix(case.formula, con, table="d", ensure_full_rank=case.full_rank)


def kept(R, data):
    """The rows of the data that a design keeps."""
    return data.loc[R.index].reset_index(drop=True)


def remote_check(case, kind):
    def check(data, only=None):
        """The failures (where, message) on these data, of one operation or of all of them."""
        rng, failures = np.random.default_rng([case.seed, 7]), []
        with database(kind, data) as (con, _, read), warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            stored = read()
            R = reference(case.formula, stored, "drop", case.full_rank)
            D = remote_design(case, con, kind)
            assert D.columns == list(R.columns)

            def attempt(where, ask, check):
                if only in (None, where):
                    try:
                        check(ask())
                    except AssertionError as e:
                        failures.append((where, str(e).splitlines()[0]))

            for mode in ("plain", "scaled", "filtered"):
                asked = requests(mode, D, dense(R), kept(R, stored))
                for what, ask, check_value, _ in asked:
                    attempt(f"{kind}, {mode} / {what}", ask, check_value)
                together = [a for a in asked if a[3]]
                together = {f"v{i}": together[j] for i, j in enumerate(rng.integers(0, len(together), 6))}  # (some twice)
                form = str(rng.choice(["with", "functions"]))
                if form == "with":
                    with XtX.design_fuse() as out:
                        out.output(**{v: ask() for v, (_, ask, _, _) in together.items()})
                else:
                    out = XtX.design_fuse(**{v: ask for v, (_, ask, _, _) in together.items()})
                for v, (what, _, check_value, _) in together.items():
                    attempt(f"{kind}, {mode}, design_fuse ({form}) / {what}", lambda v=v: out[v], check_value)
        return failures

    def again(data, where):
        for _, message in check(data, where):
            raise AssertionError(message)

    failures = check(case.data)
    if failures:
        report(case, [(where, message, lambda d, where=where: again(d, where)) for where, message in failures])


@pytest.mark.parametrize("kind", ["duckdb", "sqlite"])
@pytest.mark.parametrize("seed", seeds(6, 80))
def test_remote(seed, kind):
    remote_check(Case(seed, remote=True), kind)


@pytest.mark.parametrize("kind", ["duckdb", "sqlite"])
@pytest.mark.parametrize("seed", seeds(4, 80))
def test_remote_badly_conditioned(seed, kind):
    remote_check(Hard(seed, remote=True), kind)


def test_remote_variance_of_zero():
    """The covariance of a fit that dropped a column has zeros there. (The zero eigenvalue of the column `b` was found
    as 2e-16, and multiplied by the largest variance.)"""
    data = pd.DataFrame({"a": [1.0, 1.0], "b": [1.0, 1.0], "c": [1e-8, 1e-8]})
    V = np.array([[6.76, 0, 4.42e8], [0, 0, 0], [4.42e8, 0, 3.38e16]])
    con = sqlite3.connect(":memory:")
    data.to_sql("d", con, index=False)
    D = design_matrix("~ 0 + a + b + c", con, table="d")
    np.testing.assert_allclose(quadratic_diagonal(D, V).to_numpy(), 6.76 + 2 * 4.42 + 3.38, rtol=1e-12)




# ---------------------------------------------------------------------------
# A table that changes after the design was made: an error, or the right number
# ---------------------------------------------------------------------------

# What happens to the table: statements for the row `id`, with the next free id in {new}. The last is for SQLite,
# where a numeric column can hold text.
COLUMNS = "y, x, x2, z, k, f, g, h, w, gb, key"
CHANGES = {
    "nothing": [],
    "more rows": [f"INSERT INTO d ({COLUMNS}, id) SELECT {COLUMNS}, {{new}} FROM d WHERE id = {{id}}"],
    "fewer rows": ["DELETE FROM d WHERE id = {id}"],
    "a row with a new level": [f"INSERT INTO d ({COLUMNS}, id) SELECT {COLUMNS}, {{new}} FROM d WHERE id = {{id}}",
                               "UPDATE d SET g = 'new' WHERE id = {new}"],
    "a new level": ["UPDATE d SET g = 'new' WHERE id = {id}"],
    "a missing value": ["UPDATE d SET x = NULL, g = NULL WHERE id = {id}"],
    "another row": ["DELETE FROM d WHERE id = {id}", f"INSERT INTO d ({COLUMNS}, id) SELECT {COLUMNS}, {{new}} FROM d WHERE id = {{other}}"],
    "text": ["UPDATE d SET x = {text}, z = {text} WHERE id = {id}"],
}


def changed_check(case, kind):
    def check(data, only=None):
        rng, failures = np.random.default_rng([case.seed, 8]), []
        names = [c for c in CHANGES if c != "text" or kind == "sqlite"]
        what = names[case.seed % len(names)]
        known = case.seed // len(names) % 2 == 0
        text = ["'NA'", "''", "'2020-01-05'", "'12abc'"][rng.integers(4)]
        with database(kind, data) as (con, execute, read), warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            stored = read()
            R = reference(case.formula, stored, "drop", case.full_rank)
            D = remote_design(case, con, kind)
            if known:  # (the design has read its levels and some rows)
                first = requests("plain", D, dense(R), kept(R, stored))
                for i in rng.integers(0, len(first), 2):
                    first[i][1]()
            ids = kept(R, stored)["id"].to_numpy()
            pick = dict(id=ids[rng.integers(len(ids))], other=ids[rng.integers(len(ids))], new=len(data) + 1000, text=text)
            for sql in CHANGES[what]:
                execute(sql.format(**pick))
            stored = read()
            if what == "text":  # (no number is right, for a design that has the variables)
                refused = bool(re.search(r"\b[xz]\b", case.formula))
                stored["x"], stored["z"] = (pd.to_numeric(stored[v], errors="coerce") for v in "xz")
            R = reference(R.model_spec if known else case.formula, stored, "drop", case.full_rank)
            rows, X = kept(R, stored), dense(R)
            if what != "text":
                refused = known and bool(re.search(r"\bg\b", case.formula)) and bool((rows["g"] == "new").any())
            refusal = "has the text" if what == "text" else "the design again" if known and what != "nothing" else None
            for name, ask, check_value, _ in requests("plain", D, X, rows):
                where = f"{kind}, {what} ({'a design that has read the table' if known else 'a new design'}) / {name}"
                if only not in (None, where):
                    continue
                try:
                    value = ask()
                    if hasattr(value, "to_frame"):
                        value.to_frame(keep="id")
                except Exception as e:  # (an error is right only when it says that the data changed, or that they are text)
                    if refusal is None or refusal not in str(e):
                        failures.append((where, f"{type(e).__name__}: {e}".splitlines()[0]))
                    continue
                try:
                    assert not refused, f"{name}: a number, and not an error"
                    check_value(value)
                except AssertionError as e:
                    failures.append((where, str(e).splitlines()[0]))
        return failures

    def again(data, where):
        for _, message in check(data, where):
            raise AssertionError(message)

    failures = check(case.data)
    if failures:
        report(case, [(where, message, lambda d, where=where: again(d, where)) for where, message in failures])


@pytest.mark.parametrize("kind", ["duckdb", "sqlite"])
@pytest.mark.parametrize("seed", seeds(10, 160))
def test_changed_table(seed, kind):
    case = Case(seed, remote=True)
    case.formula += " + g + x"  # (the variables that change)
    changed_check(case, kind)


# ---------------------------------------------------------------------------
# Two threads, each with its design on the same connection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", seeds(2, 40))
def test_threads_with_one_connection(seed):
    """The designs have the same formula, hence statements and results of one shape, and tables with other values."""
    case = Case(seed, remote=True)
    with database("duckdb", case.data) as (con, execute, read), warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        execute("CREATE TABLE e AS SELECT * REPLACE (y + 1 AS y, 2 * z AS z, 1 - w AS w) FROM d")
        asked = []
        for table in "de":
            stored = con.execute(f"SELECT * FROM {table} ORDER BY id").df()
            R = reference(case.formula, stored, "drop", case.full_rank)
            D = design_matrix(case.formula, con.table(table) if seed % 2 else con, table=None if seed % 2 else table,
                              ensure_full_rank=case.full_rank)
            asked.append([r for r in requests("plain", D, dense(R), kept(R, stored)) if r[3]])
        failures, start = [], threading.Barrier(2)

        def work(which):
            start.wait()
            for _ in range(4):
                for name, ask, check, _ in asked[which]:
                    try:
                        check(ask())
                    except Exception as e:  # noqa: BLE001
                        failures.append(f"design {which} / {name}: {type(e).__name__}: {e}".splitlines()[0])

        with XtX.design_fuse() as out:  # (a block belongs to its thread: the others compute at once)
            threads = [threading.Thread(target=contextvars.copy_context().run, args=(work, i)) for i in range(2)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            out.output(xtx=asked[0][0][1]())
        asked[0][0][2](out["xtx"])
    if failures:
        failures.sort(key=lambda f: "AssertionError" not in f)  # (wrong numbers first)
        pytest.fail(f"{len(failures)} failure(s) in two threads, {case.describe().splitlines()[0]}\n" + "\n".join(failures[:4]), pytrace=False)
