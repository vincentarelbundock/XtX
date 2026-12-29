"""Groups of identical rows of a design (a port of R's design_row_groups()).

Internal, as in R: neither function is exported from XtX.

Two rows of a design give the same row in the model matrix, and in every
row-wise computation, when the inputs their entries depend on have the same
bits: the codes of the factors, the values of the numeric variables, and the
row's scale. The rows are hashed and every match is confirmed by comparing
the bits exactly (core/groups.c, shared with R).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._numpy import unwrap
from . import _core


@dataclass
class RowGroups:
    """The groups of identical rows of a design, from :func:`design_row_groups`.

    ``codes`` (int32, ``n``) is the group of each row, ``0`` to ``U - 1`` in
    order of first appearance; ``first`` (int32, ``U``) the index (0-based)
    of the first row of each group; ``counts`` (int64, ``U``) the number of
    rows in each group. ``U`` is ``len(first)``.
    """

    codes: np.ndarray
    first: np.ndarray
    counts: np.ndarray

    @property
    def U(self) -> int:
        return len(self.first)

    def __len__(self) -> int:
        return len(self.first)

    def __repr__(self) -> str:
        return f"<RowGroups: {len(self.codes)} rows in {self.U} groups>"


def _key_columns(D):
    """The int32 and double key columns of a design: the codes of its
    factors and the values of its numeric variables (each once), the
    columns of a dense design, and a row scale that is not constant."""
    ints, dbls, seen = [], [], set()

    def once(a):
        k = (a.__array_interface__["data"][0], a.shape, a.dtype.str, a.strides)
        if k in seen:
            return False
        seen.add(k)
        return True

    if D._structure is not None:
        for t in D._unscaled()._structure.terms:
            for c in t.components:
                if c.kind == "f":
                    a = np.ascontiguousarray(c.codes, dtype=np.int32)
                    if once(a):
                        ints.append(a)
                else:
                    a = np.asfortranarray(c.values, dtype=np.float64)
                    if once(a):
                        dbls.append(a)
    else:
        dbls.append(np.asfortranarray(D._dense, dtype=np.float64))
    s = D._scale
    if s is not None and s.size and not (s.view(np.uint64) == s.view(np.uint64)[0]).all():
        dbls.append(np.ascontiguousarray(s, dtype=np.float64))
    return ints, dbls


def design_row_groups(D) -> RowGroups:
    """Groups of identical rows of a design.

    Finds the rows of ``D`` whose inputs (factor codes, numeric values and
    row scales) have the same bits, and therefore give the same row in the
    model matrix and in every row-wise computation. Use it to compute once
    per distinct row and expand (``result[g.codes]``), or to weight distinct
    rows by their counts when averaging. A dense design (one built from an
    array) is grouped by the bits of its entries.

    Parameters
    ----------
    D : Design
        A design in memory.

    Returns
    -------
    RowGroups
        ``codes``: the group of each row, ``0`` to ``U - 1``, in order of
        first appearance; ``first``: the index (0-based) of the first row of
        each group; ``counts``: the number of rows in each group.

    Examples
    --------
    >>> import pandas as pd, XtX
    >>> from formulaic import model_matrix
    >>> from XtX._rowgroups import design_row_groups
    >>> d = pd.DataFrame({"x": [1.0, 2, 3] * 4, "f": ["a"] * 6 + ["b"] * 6})
    >>> g = design_row_groups(model_matrix("~ x * f", d, materializer=XtX.FormulaicMaterializer))
    >>> g.codes
    array([0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5], dtype=int32)
    >>> g.counts
    array([2, 2, 2, 2, 2, 2])
    """
    D = unwrap(D)
    ints, dbls = _key_columns(D)
    codes, first = _core.row_groups(ints, dbls, D.n, 1.0)
    codes -= 1
    first -= 1
    counts = np.bincount(codes, minlength=len(first)).astype(np.int64, copy=False)
    return RowGroups(codes, first, counts)
