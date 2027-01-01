"""Bounded materialization of a design."""

from __future__ import annotations

from . import _core


def dense_chunks(D, chunk=_core.DENSE_CHUNK):
    """The dense matrix, chunk by chunk of rows: (start, stop, X)."""
    # Bound each materialized block to about 8 MiB (or one wide row).
    chunk = min(chunk, _core.block_rows(D.p))
    for i0 in range(0, D.n, chunk):
        i1 = min(D.n, i0 + chunk)
        yield i0, i1, D._fill_rows(i0, i1)
