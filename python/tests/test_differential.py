"""Randomized differential tests (xtx#71m3): every representation of a design against a dense reference.

Each seed draws a data set and a formula (dtypes int8/int32/bool/float32/float64, factors with an unused or a single
level, missing values, magnitudes from 1e-150 to 1e150, repeated rows, rank deficiency, transforms and
interactions), then compares the products of each representation (structured, dense, scaled rows, row subset,
column subset, combination D1 - D0, remote plain, compressed, scaled and filtered) with numpy on formulaic's dense
matrix.  The fast tier runs a few seeds; ``XTX_TESTS=full`` runs many more, as in the R package.

Tolerances.  A product is a sum; its rounding error is bounded by a multiple of eps times the same sum of absolute
values (the condition number of a sum is sum|t| / |sum t|).  Each entry is held to ``TOL * ref_abs`` where
``ref_abs`` is the product of the absolute values (|X|' |W| |X| for X'WX, ...), and ``TOL = 64 (n + p) eps``.  For a
combination the bound uses |X1| + |X0|, the entries that are added.  Least squares fits are compared on fitted values
(unique also when the design is rank deficient), with a bound proportional to the condition number of the
column-equilibrated design.  NaN and +-Inf must be where the dense products have them.

On a failure the message gives the seed, the representation, the operation, and a case reduced to a few rows.
"""

import os
import warnings

import numpy as np
import pandas as pd
import pytest
from formulaic import model_matrix

import XtX

FULL = os.environ.get("XTX_TESTS", "") == "full"
FAST_SEEDS = list(range(25))
FULL_SEEDS = list(range(25, 250))
FAST_REMOTE = list(range(8))
FULL_REMOTE = list(range(8, 80))
full_only = pytest.mark.skipif(not FULL, reason="the full tier (XTX_TESTS=full)")
EPS = np.finfo(float).eps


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


# ---------------------------------------------------------------------------
# Random cases
# ---------------------------------------------------------------------------

KDTYPES = ["float64", "float32", "int8", "int32", "bool"]


def make_data(rng, n):
    """A data frame: y, x, x2 (= 2 x: collinear), z (> 0), k (a random dtype), f (factor with an unused level),
    g (factor), h (one level), w (weights), id."""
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
    flev = list("abcd")
    f = pd.Categorical(rng.choice(flev[:3], m), categories=flev)  # "d" unused
    d = pd.DataFrame({
        "y": rng.normal(size=m), "x": x, "x2": 2 * x, "z": np.round(rng.uniform(0.5, 3, m), 3), "k": k, "f": f,
        "g": rng.choice(["u", "v", "w"], m), "h": ["one"] * m, "w": rng.uniform(0.0, 2.0, m),
        "gb": rng.integers(0, 3, m),
    })
    d.loc[rng.random(m) < 0.15, "w"] = 0.0
    if m < n:
        d = d.iloc[rng.integers(0, m, n)].reset_index(drop=True)
    d["id"] = np.arange(n)
    return d, dict(kdt=kdt, mag=mag, mag_rows=mag_rows, m=m)


ATOMS = ["x", "f", "k", "f:x", "f:k", "k:x", "np.log(z)", "I(x ** 2)", "f:g", "x:z", "h", "x2", "g", "poly(z, 2)",
         "f * np.log(z)", "abs(x)"]
REMOTE_ATOMS = ["x", "f", "k", "f:x", "k:x", "np.log(z)", "I(x ** 2)", "f:g", "x:z", "x2", "g", "abs(x)",
                "np.sqrt(z)", "f * np.log(z)"]


def make_formula(rng, atoms, info):
    pool = list(atoms)
    if info["mag"] >= 1e8:  # (x^2 and x:x2 would overflow the products)
        pool = [a for a in pool if a not in ("I(x ** 2)",)]
    terms = list(rng.choice(pool, int(rng.integers(1, 5)), replace=False))
    if info["mag"] >= 1e8 and "x" in " ".join(terms) and "x2" in terms:
        terms.remove("x2")
    f = "y ~ " + " + ".join(terms or ["x"])
    return f.replace("y ~ ", "y ~ 0 + ") if rng.random() < 0.2 else f


class Case:
    def __init__(self, seed, remote=False):
        rng = np.random.default_rng(seed)
        self.seed, self.remote = seed, remote
        n = int(rng.integers(40, 160 if remote else 100))
        self.data, self.info = make_data(rng, n)
        self.formula = make_formula(rng, REMOTE_ATOMS if remote else ATOMS, self.info)
        self.na = "drop"
        self.full_rank = rng.random() > 0.15
        if not remote and rng.random() < 0.4:
            d = self.data
            miss = rng.random(n) < 0.08
            if rng.random() < 0.5:
                self.na = "ignore"  # NaN and Inf stay in the matrix
                d.loc[miss, "x"] = np.nan
                d.loc[rng.random(n) < 0.03, "x"] = np.inf
                d["x2"] = 2 * d["x"]
            else:
                d.loc[miss, "x"] = np.nan
                d.loc[rng.random(n) < 0.05, "f"] = np.nan
        elif remote and rng.random() < 0.4:
            d = self.data
            d.loc[rng.random(n) < 0.08, "x"] = np.nan
            d.loc[rng.random(n) < 0.05, "g"] = None
        self.nan_weights = rng.random() < 0.15

    def describe(self, data=None):
        d = self.data if data is None else data
        return (f"seed={self.seed} remote={self.remote} formula={self.formula!r} na_action={self.na!r} "
                f"ensure_full_rank={self.full_rank} info={self.info}\ndata={d.to_dict('list')!r}")


def reference(formula, data, na, full_rank):
    """formulaic's matrix, of the data with narrow numeric dtypes widened to float64 (XtX multiplies the
    variables of an interaction in float64, deliberately; see design_matrix())."""
    d = data.copy()
    if d["k"].dtype != bool:
        d["k"] = d["k"].astype(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mm_ = model_matrix(formula, d, na_action=na, ensure_full_rank=full_rank)
    mm_ = mm_.rhs if hasattr(mm_, "rhs") else mm_
    return mm_


# ---------------------------------------------------------------------------
# In-memory representations: (object, dense reference, |entries| for the bound)
# ---------------------------------------------------------------------------

def representations(case, data):
    def rng(j):  # (one stream per representation, so that a reduced case keeps the others' draws)
        return np.random.default_rng([case.seed, 1000 + j])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        D = XtX.design_matrix(case.formula, data, na_action=case.na, ensure_full_rank=case.full_rank)
    R = reference(case.formula, data, case.na, case.full_rank)
    X = np.asarray(R.to_numpy(), dtype=float)
    assert D.columns == list(R.columns)
    n, p = X.shape
    out = {"structured": (D, X, np.abs(X)),
           "dense": (XtX.design_matrix(np.asfortranarray(X.copy())), X, np.abs(X))}
    r = rng(1)
    s = np.round(r.normal(size=n), 2)
    s[r.random(n) < 0.1] = 0.0
    with np.errstate(all="ignore"):
        Xs = s[:, None] * X
    out["scaled"] = (s * D, Xs, np.abs(Xs))
    rows = rng(2).integers(0, n, max(1, n - 3)) if n else np.zeros(0, dtype=int)
    out["rows"] = (D[rows], X[rows], np.abs(X[rows]))
    out["scaled_rows"] = ((s * D)[rows], Xs[rows], np.abs(Xs[rows]))
    if p:
        r = rng(3)
        cols = r.choice(p, int(r.integers(1, p + 2)), replace=True)
        out["cols"] = (D[:, cols], X[:, cols], np.abs(X[:, cols]))
    # D1 - D0: x shifted, f set to its first level where present (the same rows are kept)
    d1 = data.assign(x=data["x"] + 1.0, z=data["z"] * 1.5)
    f0 = data["f"].copy()
    f0[f0.notna()] = "a"
    d0 = data.assign(f=f0)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            J = XtX.design_matrix(D, d1) - XtX.design_matrix(D, d0)
            X1 = np.asarray(R.model_spec.get_model_matrix(widen(d1)).to_numpy(), float)
            X0 = np.asarray(R.model_spec.get_model_matrix(widen(d0)).to_numpy(), float)
    except ValueError:
        J = None  # (missing values drop different rows of the two data sets)
    if J is not None and X1.shape == X0.shape == (n, p):
        with np.errstate(all="ignore"):
            out["combination"] = (J, X1 - X0, np.abs(X1) + np.abs(X0))
            s1 = np.round(rng(4).uniform(0.5, 2, n), 2)
            out["combination_scaled"] = (s1 * XtX.design_matrix(D, d1) - XtX.design_matrix(D, d0),
                                         s1[:, None] * X1 - X0, np.abs(s1[:, None] * X1) + np.abs(X0))
    return out


def widen(d):
    d = d.copy()
    if d["k"].dtype != bool:
        d["k"] = d["k"].astype(np.float64)
    return d


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------

def operations(case, obj, X, A):
    """(name, thunk) pairs; each thunk raises AssertionError on a mismatch."""
    n, p = X.shape
    rng = np.random.default_rng([case.seed, 2000])
    rp = np.random.default_rng([case.seed, 2001])  # (draws of size p: kept by a reduced case)
    tol = 64 * (n + p + 1) * EPS
    b = np.round(rp.normal(size=p), 3)
    B = np.round(rp.normal(size=(p, 2)), 3)
    y = np.round(rng.normal(size=n), 3)
    Y = np.round(rng.normal(size=(n, 2)), 3)
    w = np.round(rng.uniform(0, 2, n), 3)
    w[rng.random(n) < 0.15] = 0.0
    if case.nan_weights and n:
        w[rng.integers(0, n)] = np.nan
    aw = np.abs(w)
    V = np.round(rp.normal(size=(p, p)) / max(p, 1), 3)
    V = V @ V.T / max(p, 1)
    by = rng.integers(0, 3, n)
    G = 3
    r2 = np.random.default_rng([case.seed, 2002])  # (gram_diagonal(), bilinear_diagonal())
    sw = np.round(r2.normal(size=n), 3)
    s2 = np.round(r2.normal(size=n), 2)
    s2[r2.random(n) < 0.1] = 0.0
    Vn = np.round(r2.normal(size=(p, p)) / max(p, 1), 3)  # (not symmetric)
    Vr = np.round(r2.normal(size=(p, 2)), 3)
    Z = np.round(r2.normal(size=(n, 2)), 3)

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
        I = rb.choice(p, int(rb.integers(1, p + 2)), replace=True)
        J = rb.choice(p, int(rb.integers(1, p + 2)), replace=True)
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
            present = [g for g in range(G) if np.any(by == g)]
            got = obj.crossprod(weights=w, by=by)
            ref = np.stack([mm(X[by == g].T, X[by == g] * w[by == g, None]) for g in present])
            ref_abs = np.stack([mm(A[by == g].T, A[by == g] * aw[by == g, None]) for g in present])
            close(got, ref, ref_abs, tol, "crossprod(weights=, by=)")
            order = np.arange(len(present))[::-1]
            got = obj[:, I].crossprod(obj[:, J], by=by, groups=order)
            ref = np.stack([mm(XI[by == present[k]].T, XJ[by == present[k]]) for k in order])
            ref_abs = np.stack([mm(AI[by == present[k]].T, AJ[by == present[k]]) for k in order])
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
        with np.errstate(all="ignore"):
            ref = (mm(X, V) * X).sum(1)
            ref_abs = (mm(A, np.abs(V)) * A).sum(1)
            close(XtX.quadratic_diagonal(obj, V), ref, ref_abs, tol * 4, "quadratic_diagonal")

    def gram_diag():
        with np.errstate(all="ignore"):
            close(XtX.gram_diagonal(obj), (X * X).sum(0), (A * A).sum(0), tol, "gram_diagonal()")
            close(XtX.gram_diagonal(obj, weights=w), (X * (w[:, None] * X)).sum(0), (A * (aw[:, None] * A)).sum(0),
                  tol, "gram_diagonal(weights=)")
            close(XtX.gram_diagonal(obj, weights=sw), (X * (sw[:, None] * X)).sum(0),
                  (A * (np.abs(sw)[:, None] * A)).sum(0), tol, "gram_diagonal(signed weights)")

    def bilinear():
        with np.errstate(all="ignore"):
            Xs, As = s2[:, None] * X, np.abs(s2)[:, None] * A
            close(XtX.bilinear_diagonal(obj, Vn, s2 * obj), (mm(X, Vn) * Xs).sum(1), (mm(A, np.abs(Vn)) * As).sum(1),
                  tol * 4, "bilinear_diagonal(D, V, s * D)")
            close(XtX.bilinear_diagonal(obj, Vr, Z), (mm(X, Vr) * Z).sum(1), (mm(A, np.abs(Vr)) * np.abs(Z)).sum(1),
                  tol * 4, "bilinear_diagonal(D, V, Z)")
            close(XtX.bilinear_diagonal(Z, Vr.T, obj), (mm(Z, Vr.T) * X).sum(1),
                  (mm(np.abs(Z), np.abs(Vr.T)) * A).sum(1), tol * 4, "bilinear_diagonal(Z, V, D)")

    def statistic():
        with np.errstate(all="ignore"):
            S = np.vstack([mm(X[by == g].T, w[by == g]) for g in range(G)])
            Sa = np.vstack([mm(A[by == g].T, aw[by == g]) for g in range(G)])
            present = [g for g in range(G) if np.any(by == g)]
            got = XtX.design_statistic(obj, "sum", by=by, weights=w)
            close(got.to_numpy(), S[present], Sa[present], tol, "design_statistic(sum, by)")
            tot = np.array([w[by == g].sum() for g in present])
            got = XtX.design_statistic(obj, "mean", by=by, weights=w)
            close(got.to_numpy(), S[present] / tot[:, None], Sa[present] / np.abs(tot[:, None]), tol * 4,
                  "design_statistic(mean, by)")

    def moments():
        with np.errstate(all="ignore"):
            m = XtX.augmented_gram(obj, y, weights=w)
            close(m["xtx"], mm(X.T, X * w[:, None]), mm(A.T, A * aw[:, None]), tol, "moments xtx")
            close(m["xty"], mm(X.T, w * y), mm(A.T, np.abs(w * y)), tol, "moments xty")
            close(m["yty"], np.sum(w * y * y), np.sum(aw * y * y), tol, "moments yty")
            if np.all(np.isfinite(w)) and w.sum() > 0:
                yb = np.sum(w * y) / w.sum()
                close(m["tss"], np.sum(w * (y - yb) ** 2), np.sum(aw * y * y), tol * 4, "moments tss")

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

    def lstsq():
        if not (n > p and np.all(np.isfinite(X))) or p == 0:
            return
        sc = np.sqrt(np.sum(X * X, axis=0))
        if np.any(sc == 0) or np.any(sc > 1e150) or np.any(sc < 1e-150):
            return
        Xe = X / sc
        sv = np.linalg.svd(Xe, compute_uv=False)
        keep = sv > sv[0] * 1e-9
        kappa = sv[0] / sv[keep][-1]
        if kappa > 1e7:
            return
        q = XtX.qr(obj)
        coef, *_ = np.linalg.lstsq(Xe, y, rcond=1e-9)
        ref = Xe @ coef
        assert q.rank == int(keep.sum()), f"qr rank {q.rank} != {int(keep.sum())}"
        err = np.max(np.abs(q.fitted(y) - ref))
        bound = 1e3 * kappa * EPS * max(np.linalg.norm(y), 1.0)
        assert err <= bound, f"qr fitted: error {err:.3g} > {bound:.3g} (kappa {kappa:.3g})"

    return [("matmul", matmul), ("tmatmul", tmatmul), ("crossprod", crossprod), ("gram_blocks", gram_blocks),
            ("sums", sums), ("quad", quad), ("gram_diag", gram_diag), ("bilinear", bilinear),
            ("statistic", statistic), ("moments", moments), ("finite", finite), ("dense", dense), ("qr", lstsq)]


def run_one(case, data, rep, op):
    reps = representations(case, data)
    if rep not in reps:
        return
    obj, X, A = reps[rep]
    dict(operations(case, obj, X, A))[op]()


def reduce_rows(fails, data, budget=150):
    """Drop chunks of rows while `fails(data)` stays true (a light ddmin); the smallest failing data."""
    chunk = max(1, len(data) // 2)
    while chunk >= 1 and budget > 0:
        i, shrunk = 0, False
        while i < len(data) and budget > 0:
            cand = data.drop(data.index[i:i + chunk]).reset_index(drop=True)
            budget -= 1
            if len(cand) and fails(cand):
                data, shrunk = cand, True
            else:
                i += chunk
        if not shrunk:
            chunk //= 2
    return data


def check_case(case):
    failures = []
    with np.errstate(all="ignore"):
        reps = representations(case, case.data)
    for rep, (obj, X, A) in reps.items():
        for op, thunk in operations(case, obj, X, A):
            if known(rep, op, X):
                continue
            try:
                thunk()
            except AssertionError as e:
                failures.append((rep, op, str(e)))
    if failures:
        lines = []
        for rep, op, msg in failures[:4]:
            def fails(d, rep=rep, op=op, what=msg.split(":")[0]):
                try:
                    run_one(case, d, rep, op)
                except AssertionError as e:  # (the same failure: the same message up to its first colon)
                    return str(e).split(":")[0] == what
                except Exception:
                    return False
                return False
            small = reduce_rows(fails, case.data)
            lines.append(f"[{rep} / {op}] {msg}\n  reduced: {case.describe(small)}")
        pytest.fail(f"{len(failures)} failure(s), {case.describe().splitlines()[0]}\n" + "\n".join(lines))


def known(rep, op, X):
    """Cells known to fail (each has a minimal test marked xfail below)."""
    return False


def test_quad_column_subset_infinite_entry():
    d = pd.DataFrame({"x": [np.inf, 1.0]})
    D = XtX.design_matrix("~ x", d, na_action="ignore")
    X = np.asarray(D)[:, [1]]
    with np.errstate(all="ignore"):
        ref = np.sum((X @ np.eye(1)) * X, axis=1)  # [inf, 1]
        got = XtX.quadratic_diagonal(D[:, [1]], np.eye(1))  # (was [nan, 1]: V padded with zeros)
    np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("seed", FAST_SEEDS)
def test_memory(seed):
    check_case(Case(seed))


@full_only
@pytest.mark.parametrize("seed", FULL_SEEDS)
def test_memory_full(seed):
    check_case(Case(seed))


# ---------------------------------------------------------------------------
# Remote designs (DuckDB): plain, compressed, scaled, filtered
# ---------------------------------------------------------------------------

def remote_check(seed):
    duckdb = pytest.importorskip("duckdb")
    case = Case(seed, remote=True)
    con = duckdb.connect()
    try:
        con.register("__t", case.data)
        con.execute("CREATE TABLE d AS SELECT * FROM __t")
        con.unregister("__t")
        df = con.execute("SELECT * FROM d").df()  # what DuckDB holds
        if case.nan_weights:
            con.execute(f"UPDATE d SET w = NULL WHERE id = {int(df['id'].iloc[0])}")
            df = con.execute("SELECT * FROM d").df()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            E = XtX.design_matrix(case.formula, df, ensure_full_rank=case.full_rank)
        Rf = reference(case.formula, df, "drop", case.full_rank)
        Xfull = np.asarray(Rf.to_numpy(), float)
        r = df.loc[E.index].reset_index(drop=True)
        failures = []
        for mode in ("plain", "compressed", "scaled", "filtered"):
            D = XtX.design_matrix(case.formula, con, table="d", ensure_full_rank=case.full_rank,
                                  compress=(mode == "compressed"))
            assert D.columns == list(Rf.columns)
            X, rr = Xfull, r
            if mode == "scaled":
                obj = D.column("z - 1.5") * D
                X = (rr["z"].to_numpy() - 1.5)[:, None] * Xfull
            elif mode == "filtered":
                obj = D.filter(D.column("z") > 1.2)
                keep = (rr["z"] > 1.2).to_numpy()
                X, rr = Xfull[keep], rr[keep].reset_index(drop=True)
            else:
                obj = D
            try:
                remote_ops(case, mode, obj, X, rr)
            except AssertionError as e:
                failures.append(f"[remote {mode}] {e}")
            if mode == "compressed" and case.info["m"] < len(case.data) // 2:
                # few distinct rows: compress=True must have used the cells
                if not any("AS MATERIALIZED" in q for q in D._log):
                    failures.append("[remote compressed] compress=True did not compress")
        if failures:
            pytest.fail(f"{case.describe()}\n" + "\n".join(failures))
    finally:
        con.close()


def by_id(col, rr):
    fr = col.to_frame(keep="id").set_index("id")
    return fr.loc[rr["id"]].to_numpy()


def remote_ops(case, mode, obj, X, rr):
    n, p = X.shape
    A = np.abs(X)
    tol = 64 * (n + p + 1) * EPS
    w = rr["w"].to_numpy(dtype=float)
    y = rr["y"].to_numpy(dtype=float)
    aw = np.abs(w)
    with np.errstate(all="ignore"):
        close(obj.crossprod(), mm(X.T, X), mm(A.T, A), tol, "crossprod()")
        close(obj.crossprod(weights="w"), mm(X.T, X * w[:, None]), mm(A.T, A * aw[:, None]), tol,
              "crossprod(weights=)")
        close(obj.T @ "y", mm(X.T, y), mm(A.T, np.abs(y)), tol, "D.T @ y")
        close(obj.sum(), X.sum(0), A.sum(0), tol, "sum()")
        close(obj.sum(weights="w"), mm(X.T, w), mm(A.T, aw), tol, "sum(weights=)")
        if n:
            close(obj.mean(), X.mean(0), A.mean(0), tol, "mean()")
        b = np.linspace(-1, 1, p)
        if n:
            close(by_id(obj @ b, rr)[:, 0], mm(X, b), mm(A, np.abs(b)), tol, "D @ b")
            V = np.eye(p) * 0.5 + 0.1
            close(by_id(XtX.quadratic_diagonal(obj, V), rr)[:, 0], (mm(X, V) * X).sum(1),
                  (mm(A, np.abs(V)) * A).sum(1), tol * 4, "quadratic_diagonal")
            Vn = V + 0.05 * np.subtract.outer(np.arange(p), np.arange(p))  # (not symmetric)
            z = rr["z"].to_numpy(dtype=float)
            close(by_id(XtX.bilinear_diagonal(obj, Vn, obj.column("z") * obj if mode != "scaled" else obj), rr)[:, 0],
                  (mm(X, Vn) * (z[:, None] * X if mode != "scaled" else X)).sum(1),
                  (mm(A, np.abs(Vn)) * (z[:, None] * A if mode != "scaled" else A)).sum(1), tol * 4,
                  "bilinear_diagonal(D, V, z * D)")
        close(XtX.gram_diagonal(obj), (X * X).sum(0), (A * A).sum(0), tol, "gram_diagonal()")
        close(XtX.gram_diagonal(obj, weights="w"), (X * (w[:, None] * X)).sum(0), (A * (aw[:, None] * A)).sum(0), tol,
              "gram_diagonal(weights=)")
        if mode != "scaled":  # (not available on a scaled remote design: NotImplementedError)
            g = rr["gb"]
            levels = sorted(g.unique())
            S = np.vstack([mm(X[(g == lv).to_numpy()].T, w[(g == lv).to_numpy()]) for lv in levels]) \
                if levels else np.zeros((0, p))
            Sa = np.vstack([mm(A[(g == lv).to_numpy()].T, aw[(g == lv).to_numpy()]) for lv in levels]) \
                if levels else np.zeros((0, p))
            got = XtX.design_statistic(obj, "sum", by="gb", weights="w")
            assert list(got.index) == levels, f"design_statistic groups {list(got.index)} != {levels}"
            close(got.to_numpy(), S, Sa, tol, "design_statistic(sum, by)")
            m = XtX.augmented_gram(obj, "y", weights="w")
            close(m["xtx"], mm(X.T, X * w[:, None]), mm(A.T, A * aw[:, None]), tol, "moments xtx")
            close(m["xty"], mm(X.T, w * y), mm(A.T, np.abs(w * y)), tol, "moments xty")


@pytest.mark.parametrize("seed", FAST_REMOTE)
def test_remote(seed):
    remote_check(seed)


@full_only
@pytest.mark.parametrize("seed", FULL_REMOTE)
def test_remote_full(seed):
    remote_check(seed)
