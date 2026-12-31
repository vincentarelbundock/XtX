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

from . import _core

# The tables of the quadratic kernel above this many doubles: the dense path.
QUAD_CAP = _core.TABLE_CAP
# Rows per chunk of the dense path (products of designs that the structured
# kernels decline: a non-finite value, a magnitude that could overflow).
CHUNK = _core.DENSE_CHUNK


def product(D, op, B, vec):
    """Use a rectangular contraction for multiple dense responses."""
    if D._scale is not None or (D._dense is not None and not D._dense.flags.f_contiguous):
        return None
    from ._plan import primitive, primitive_matrices

    if B.shape[1] != 1:
        matrix = D._matrix_view()
        if op == "transpose" and matrix is not None and D.n and D.p and B.shape[1]:
            return primitive_matrices((matrix, B), "cross", None, D._threads())
        return None

    out = primitive(D, op, B[:, 0])
    return out if out is None or vec else out[:, None]


def contraction(X, w, Y=None):
    """Keep the weight on the right operand. Multiple scales need the fold checks."""
    if X._scale is not None:
        return None
    if Y is not None and Y._scale is not None:
        if w is not None:
            return None
        w, Y = Y._scale, Y._unscaled()
    # A single row scale of the same design is a weighted Gram. Keep both
    # spellings on the same path, including range checks and fallback.
    if (Y is not None and X._cache is Y._cache and X._structure is Y._structure
            and X._dense is Y._dense and (w is None or w.size == X.n)):
        return X.crossprod(weights=w)
    from ._plan import primitive

    if X._dense is None:
        if Y is not None:
            return None
        # A single numeric block can be borrowed as a dense matrix.
        # Leave composite numeric formulas on the packed BLAS path.
        if X._matrix_view() is not None:
            out = primitive(X, "gram" if w is None else "weighted", w)
            if out is None:
                from . import _rows

                return _rows.gram(X, w)
            return out
        if w is not None and w.size == X.n and not X._structure.numeric_only and X.structured:
            return primitive(X, "weighted", w)
        return None
    if Y is not None and Y._dense is None:
        return None

    if w is None:
        return primitive(X, "gram" if Y is None else "cross", None, Y)
    if Y is not None:
        return primitive(X, "mixed", w, Y)
    if not X._dense.flags.f_contiguous:
        return None
    from ._rows import dense_weighted_gram

    return dense_weighted_gram(X._dense, w, X._threads())


def xty(D, Y):
    """X'Y (p x K); Y None: the column sums (p x 1)."""
    return _core.contract_xty(D._core_design(), Y, D._threads())


def gram(D, w=None):
    """X' diag(w) X, with unit weights by default."""
    return _core.gram(D._core_design(), w, D._threads())


def mult(D, B):
    """X B (n x K), B p x K."""
    return _core.contract_mult(D._core_design(), B, D._threads())


def quad(D, V):
    """diag(X V X') (n), or None when the tables would be too large."""
    return _core.contract_quad(D._core_design(), V, float(QUAD_CAP), D._threads())


def quad_sparse_rows(D):
    """Is the row kernel better than the tables for diag(X V X')? (R's
    xtx_quad_sparse_rows(): a wide design with few non-zeros per row.)"""
    ok = D._cache.get("quad_sparse")
    if ok is None:
        ok = _core.contract_quad_sparse(D._core_design())
        D._cache["quad_sparse"] = ok
    return ok


def gsum(D, codes, G, w=None):
    """Sums of the columns of X by group (G x p), weighted by w; None when the core prefers the row entries."""
    return _core.gsum(D._core_design(), codes, G, w, D._threads())


def dense_chunks(D, chunk=CHUNK):
    """The dense matrix, chunk by chunk of rows: (start, stop, X)."""
    # Bound each materialized block to about 8 MiB (or one wide row).
    chunk = min(chunk, _core.block_rows(D.p))
    for i0 in range(0, D.n, chunk):
        i1 = min(D.n, i0 + chunk)
        yield i0, i1, D._fill_rows(i0, i1)
