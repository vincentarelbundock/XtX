"""Quadratic forms and bounded materialization of a design."""

from __future__ import annotations

from . import _core

# The tables of the quadratic kernel above this many doubles: the dense path.
QUAD_CAP = _core.TABLE_CAP
# Rows per chunk of the dense path (products of designs that the structured
# kernels decline: a non-finite value, a magnitude that could overflow).
CHUNK = _core.DENSE_CHUNK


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


def dense_chunks(D, chunk=CHUNK):
    """The dense matrix, chunk by chunk of rows: (start, stop, X)."""
    # Bound each materialized block to about 8 MiB (or one wide row).
    chunk = min(chunk, _core.block_rows(D.p))
    for i0 in range(0, D.n, chunk):
        i1 = min(D.n, i0 + chunk)
        yield i0, i1, D._fill_rows(i0, i1)
