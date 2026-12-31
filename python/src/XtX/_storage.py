"""Private numerical storage for repeated row-program bindings."""

from copy import deepcopy

import numpy as np

from . import _core
from ._design import Design
from ._numpy import unwrap


def _freeze(a):
    # A subclass can override copy(). Own both the payload and any mask.
    data = np.array(a, copy=True, subok=False)
    if np.ma.isMaskedArray(a):
        return np.ma.array(data, mask=np.array(np.ma.getmask(a), copy=True), copy=False)
    return data


def _dense_snapshot(x):
    if x.ndim != 2 or x.dtype.kind not in "biuf" or not all(x.shape):
        raise ValueError("X must be a nonempty numeric matrix.")
    if np.ma.isMaskedArray(x) and np.any(np.ma.getmask(x)):
        raise ValueError("X has missing entries.")
    # Strip subclasses after checking masks. Only the capsule can access
    # the validated copy, even if the caller changes the source's write flag.
    matrix = np.asarray(x)
    return _core.prepare_dense(matrix), *matrix.shape


def _snapshot(X):
    x = unwrap(X)
    if isinstance(x, np.ndarray):
        return _dense_snapshot(x)
    if not isinstance(x, Design) or x._scale is not None:
        raise TypeError("Expected a plain local design or numeric matrix.")
    if not x.n or not x.p:
        raise ValueError("X must have at least one row and one column.")

    # A read-only view of borrowed storage is not immutable. Take a fresh
    # snapshot on each bind for designs that can alias the caller's arrays.
    owned = x._owns_storage()
    # The ordinary structured kernels already retain the private arrays
    # and validate their ranges. Reuse both without retaining the source frame.
    if owned and x._structure is not None:
        if not x.structured:
            raise ValueError("Unsupported structured design layout or product range.")
        return x._core_design(), x.n, x.p
    if owned and "row_snapshot" in x._cache:
        return x._cache["row_snapshot"]
    if x._dense is not None:
        result = _dense_snapshot(x._dense)
    else:
        # Copy only what the kernel reads, preserving component sharing.
        # The C object retains these private arrays without exposing them.
        terms = deepcopy([term.core() for term in x._structure.terms])
        design = _core.Design(x.n, x.p, terms)
        if _core.struct_ok(design, _core.TABLE_CAP) != 1:
            raise ValueError("Unsupported structured design layout or product range.")
        result = design, x.n, x.p
    if owned:
        x._cache["row_snapshot"] = result
    return result
