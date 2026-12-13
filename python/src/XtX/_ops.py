"""Products with a structured design (a port of r/R/structured.R).

Term t of a design has X_t[i, cols_t[u, k]] = N_t(i)[u] C_t[F_t(i), k], with
F_t(i) the combined level of its factors, N_t(i) the products of its numeric
columns and C_t the Kronecker product of its contrasts (the first factor
varying fastest). The C core computes sums of N's within levels (moments)
and contracts them with the C_t, one factor (mode) at a time
(core/contract.c), as R does.

Arrays exchanged with the core are column-major (Fortran) and flattened in
that order, as R's arrays are: a moment table [L, ns, K] is the flat
vector with L varying fastest.
"""

from __future__ import annotations

import numpy as np

from . import _core

# The tables of the quadratic kernel above this many doubles: the dense path.
QUAD_CAP = _core.TABLE_CAP
# Rows per chunk of the dense path (products of designs that the structured
# kernels decline: a non-finite value, a magnitude that could overflow).
CHUNK = _core.DENSE_CHUNK


class TermInfo:
    """What the products need to know of one term."""

    __slots__ = ("cols", "fcm", "L", "ns", "kc", "nf", "kf")

    def __init__(self, term, colmap):
        self.cols = term.off + np.asarray(colmap, dtype=np.int64)  # ns x kc
        self.fcm = [c for c in term.components if c.kind == "f"]
        self.L = int(np.prod([c.nrc for c in self.fcm])) if self.fcm else 1
        self.ns, self.kc = self.cols.shape
        self.nf = len(self.fcm)
        self.kf = [len(c.names) for c in self.fcm]

    def flat_cols(self):
        return self.cols.ravel(order="F")


def xty(D, Y):
    """X'Y (p x K); Y None: the column sums (p x 1)."""
    return _core.contract_xty(D.n, D.p, D._core_terms(), Y, D._threads())


def gram(D, w=None, Y=None):
    """[X Y]' diag(w) [X Y]."""
    return _core.gram(D.n, D.p, D._core_terms(), w, Y, D._threads())


def mult(D, B):
    """X B (n x K), B p x K."""
    return _core.contract_mult(D.n, D.p, D._core_terms(), B, D._threads())


def quad(D, V):
    """diag(X V X') (n), or None when the tables would be too large."""
    return _core.contract_quad(D.n, D.p, D._core_terms(), V, float(QUAD_CAP), D._threads())


def quad_sparse_rows(D):
    """Is the row kernel better than the tables for diag(X V X')? (R's
    xtx_quad_sparse_rows(): a wide design with few non-zeros per row.)"""
    ok = D._cache.get("quad_sparse")
    if ok is None:
        ok = _core.contract_quad_sparse(D.n, D.p, D._core_terms())
        D._cache["quad_sparse"] = ok
    return ok


def gsum(D, codes, G, w=None):
    """Sums of the columns of X by group (G x p), weighted by w."""
    mats = _core.gsum(D.n, D.p, D._core_terms(), [codes], [G], w, None, D._threads())
    plan = D._cache.get("gsum_plan")
    if plan is None:
        plan = _core.contract_gsum_plan(D.n, D.p, D._core_terms())
        D._cache["gsum_plan"] = plan
    return _core.contract_gsum(D.n, D.p, D._core_terms(), mats[0], plan)


def dense_chunks(D, chunk=CHUNK):
    """The dense matrix, chunk by chunk of rows: (start, stop, X)."""
    # Bound each materialized block to about 8 MiB (or one wide row).
    chunk = min(chunk, _core.block_rows(D.p))
    for i0 in range(0, D.n, chunk):
        i1 = min(D.n, i0 + chunk)
        yield i0, i1, D._fill_rows(i0, i1)
