"""Products with a structured design (a port of r/R/structured.R).

Term t of a design has X_t[i, cols_t[u, k]] = N_t(i)[u] C_t[F_t(i), k], with
F_t(i) the combined level of its factors, N_t(i) the products of its numeric
columns and C_t the Kronecker product of its contrasts (the first factor
varying fastest). The C core computes sums of N's within levels (moments);
the small products with the C_t that turn them into products with X are
done here, one factor (mode) at a time, as in R.

Arrays exchanged with the core are column-major (Fortran) and flattened in
that order, as R's arrays are: a moment table [L, ns, K] is the flat
vector with L varying fastest.
"""

from __future__ import annotations

from functools import reduce

import numpy as np

from . import _core

# The tables of the quadratic kernel above this many doubles: the dense path.
QUAD_CAP = 2**23
# Rows per chunk of the dense path (products of designs that the structured
# kernels decline: a non-finite value, a magnitude that could overflow).
CHUNK = 65536


class TermInfo:
    """What the products need to know of one term."""

    __slots__ = ("cols", "fcm", "L", "ns", "kc", "nf", "kf", "selection", "C")

    def __init__(self, term, colmap):
        self.cols = term.off + np.asarray(colmap, dtype=np.int64)  # ns x kc
        self.fcm = [c.contrast for c in term.components if c.kind == "f"]
        self.L = int(np.prod([m.shape[0] for m in self.fcm])) if self.fcm else 1
        self.ns, self.kc = self.cols.shape
        self.nf = len(self.fcm)
        self.kf = [m.shape[1] for m in self.fcm]
        self.selection = None
        self.C = None

    def flat_cols(self):
        return self.cols.ravel(order="F")

    def kron(self):
        """C_t, L x kc: the Kronecker product of the contrasts, first fastest."""
        if self.C is None:
            if self.nf == 0:
                self.C = np.ones((1, 1))
            else:
                self.C = reduce(lambda acc, cm: np.kron(cm, acc), self.fcm[1:], self.fcm[0])
        return self.C


def kron_modes(X, mats):
    """Contract the leading modes of X (flat, column-major) with the
    contrasts, one at a time: each (A,) or (A, B) contracts a mode with A
    (and B, for a factor two terms share)."""
    X = np.ravel(X, order="F")
    for m in mats:
        X = _core.kron_mode(X, m[0], m[1] if len(m) > 1 else None).ravel(order="F")
    return X


def contract(M, info, K):
    """Moments of one term, [L, ns, K], contracted with its contrasts: the
    (ns kc) x K matrix whose rows follow info.flat_cols()."""
    A = kron_modes(M, [(cm,) for cm in info.fcm])
    if info.nf == 0:
        return A.reshape((info.ns, K), order="F")
    A = A.reshape((info.ns, K, *info.kf), order="F")
    A = np.transpose(A, (0, *range(2, 2 + info.nf), 1))
    return A.reshape((info.ns * info.kc, K), order="F")


def xty(D, Y):
    """X'Y (p x K); Y None: the column sums (p x 1)."""
    info = D._info()
    K = 1 if Y is None else Y.shape[1]
    mom = _core.xty(D.n, D.p, D._core_terms(), Y, D._threads())
    out = np.zeros((D.p, K))
    for t, ti in enumerate(info):
        out[ti.flat_cols(), :] = contract(mom[t], ti, K)
    return out


def gram(D, w=None, Y=None):
    """[X Y]' diag(w) [X Y]."""
    return _core.gram(D.n, D.p, D._core_terms(), w, Y, D._threads())


def mult(D, B):
    """X B (n x K), B p x K."""
    info = D._info()
    K = B.shape[1]
    P = []
    for ti in info:
        Bt = B[ti.flat_cols(), :]
        if ti.nf == 0:
            P.append(np.asfortranarray(Bt))
            continue
        ns, nf = ti.ns, ti.nf
        A = Bt.reshape((ns, *ti.kf, K), order="F")
        A = np.transpose(A, (*range(1, 1 + nf), 0, nf + 1)).ravel(order="F")
        if ti.selection is None:
            ti.selection = [_core.selection(cm) for cm in ti.fcm]
        for f in range(nf):
            cm = ti.fcm[f]
            sel = ti.selection[f]
            if sel is None:
                A = _core.kron_mode(A, np.ascontiguousarray(cm.T), None).ravel(order="F")
            else:
                A = _core.selection_mode(A, cm.shape[1], sel[0], sel[1]).ravel(order="F")
        A = A.reshape((ns * K, ti.L), order="F")
        P.append(np.asfortranarray(A.T))
    return _core.mult(D.n, D.p, D._core_terms(), P, K, D._threads())


def quad(D, V):
    """diag(X V X') (n), or None when the tables would be too large."""
    info = D._info()
    L = np.array([ti.L for ti in info], dtype=float)
    ns = np.array([ti.ns for ti in info], dtype=float)
    kc = np.array([ti.kc for ti in info], dtype=float)
    fac = [t for t, ti in enumerate(info) if ti.L > 1]
    dcols = _core.dense_columns(D.n, D.p, D._core_terms()).astype(np.int64)
    qd = len(dcols)
    pairs = [(s, t) for i, s in enumerate(fac) for t in fac[i + 1:]]
    size = sum(L[t] * (kc[t] + ns[t] * (qd + ns[t])) for t in fac) + sum(
        L[s] * L[t] * ns[s] * ns[t] for s, t in pairs
    )
    if size > QUAD_CAP:
        return None
    S = (V + V.T) / 2
    A = [None] * len(info)
    Mself = [None] * len(info)
    for t in fac:
        ti = info[t]
        C = ti.kron()
        At = np.zeros((qd, ti.L, ti.ns), order="F")
        Mt = np.zeros((ti.L, ti.ns, ti.ns), order="F")
        for u in range(ti.ns):
            if qd > 0:
                At[:, :, u] = S[np.ix_(dcols, ti.cols[u, :])] @ C.T
            for v in range(ti.ns):
                Mt[:, u, v] = np.sum((C @ S[np.ix_(ti.cols[u, :], ti.cols[v, :])]) * C, axis=1)
        A[t] = At
        Mself[t] = Mt
    Mpair = []
    for s, t in pairs:
        cs, ct = info[s], info[t]
        Cs, Ct = cs.kron(), ct.kron()
        M = np.zeros((cs.L, ct.L, cs.ns, ct.ns), order="F")
        for u in range(cs.ns):
            for v in range(ct.ns):
                M[:, :, u, v] = Cs @ S[np.ix_(cs.cols[u, :], ct.cols[v, :])] @ Ct.T
        Mpair.append(M)
    pr = np.array(pairs, dtype=np.int32).reshape(-1)
    Sdd = np.asfortranarray(S[np.ix_(dcols, dcols)])
    return _core.quad(D.n, D.p, D._core_terms(), Sdd, A, Mself, pr, Mpair, D._threads())


def gsum(D, codes, G, w=None):
    """Sums of the columns of X by group (G x p), weighted by w."""
    info = D._info()
    mats = _core.gsum(D.n, D.p, D._core_terms(), [codes], [G], w, None, D._threads())
    M = mats[0]  # Q x G: row 0 the sums of w, then each term's moments
    out = np.zeros((D.p, G))
    q = 1
    for ti, term in zip(info, D._structure.terms):
        if not term.components:  # the intercept: the sums of the weights
            out[ti.flat_cols(), :] = M[0, :]
            continue
        rows = ti.L * ti.ns
        out[ti.flat_cols(), :] = contract(M[q:q + rows, :].ravel(order="F"), ti, G)
        q += rows
    return out.T


def dense_chunks(D, chunk=CHUNK):
    """The dense matrix, chunk by chunk of rows: (start, stop, X)."""
    for i0 in range(0, D.n, chunk):
        i1 = min(D.n, i0 + chunk)
        yield i0, i1, D._fill_rows(i0, i1)
