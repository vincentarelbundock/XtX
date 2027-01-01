"""Local buffers borrowed for a call or owned for repeated use."""

from dataclasses import replace

import numpy as np

from . import _core
from ._design import Design, _immutable
from ._numpy import unwrap


def _freeze(a):
    # Strip subclasses and own both the payload and any mask.
    data = _immutable(a)
    if np.ma.isMaskedArray(a):
        return np.ma.array(data, mask=_immutable(np.ma.getmask(a)), copy=False)
    return data


def _view(a):
    """Identity within one freeze operation, while the sources are live."""
    return a.__array_interface__["data"][0], a.dtype, a.shape, a.strides


def freeze_design(x, *, private=False, copies=None):
    """Capture the values needed by a QR, a row operator or a bound function.

    Reuse private columns. Explicit ownership also detaches from the source
    design's own arrays. Share only identical views across terms or operands.
    """
    from ._algebra import DesignColumns, DesignCombination

    copies = {} if copies is None else copies

    def capture(a):
        if a is None:
            return None
        a = np.asarray(a)
        key = _view(a)
        if key not in copies:
            copies[key] = _immutable(a)
        return copies[key]

    def component(c):
        if not private and not c.borrowed:
            return c
        return replace(c, values=capture(c.values), codes=capture(c.codes),
                       cmap=capture(c.cmap), contrast=capture(c.contrast), borrowed=False)

    if isinstance(x, DesignColumns):
        return DesignColumns(freeze_design(x._parent, private=private, copies=copies), x._cols)
    if isinstance(x, DesignCombination):
        parts = [(freeze_design(d, private=private, copies=copies), capture(s)) for d, s in x._parts]
        return DesignCombination(parts, capture(x._outer), _checked=True)

    if not private and x._owns_storage():
        if x._scale is None:
            return x
        out = x._unscaled()
    elif x._structure is not None:
        out = Design(structure=x._structure.map_components(component, data=None, kept=None, context=None))
    else:
        out = x._unscaled()
        out._dense = capture(x._dense)
        out._shared = False
        out._cache = {}
    out._scale = capture(x._scale)
    return out


def _dense_snapshot(x, copies):
    if x.ndim != 2 or x.dtype.kind not in "biuf" or not all(x.shape):
        raise ValueError("X must be a nonempty numeric matrix.")
    if np.ma.isMaskedArray(x) and np.any(np.ma.getmask(x)):
        raise ValueError("X has missing entries.")
    matrix = np.asarray(x)
    key = ("dense", _view(matrix))
    if key not in copies:
        copies[key] = _core.prepare_dense(matrix)
    return copies[key]


def _snapshot(X, *, private=False, copies=None):
    """Validated native descriptor, row count and width. Retain no source frame."""
    x = unwrap(X)
    copies = {} if copies is None else copies
    if isinstance(x, np.ndarray):
        return _dense_snapshot(x, copies), *x.shape
    if not isinstance(x, Design) or x._scale is not None:
        raise TypeError("Expected a plain local design or numeric matrix.")
    if not x.n or not x.p:
        raise ValueError("X must have at least one row and one column.")

    # A single numeric block can use the dense range limits even when
    # regrouping would be unsafe. The capsule freezes borrowed data itself.
    matrix = x._matrix_view()
    if matrix is not None and (private or not x._owns_storage() or not x.structured):
        handle = (_dense_snapshot(matrix, copies) if private else
                  x._owned_cache("prepared_dense", _dense_snapshot, matrix, copies))
        if x._dense is not None and x._owns_storage() and not private:
            # The native capsule has already checked both properties.
            x._cache["bounded"] = x._cache["finite"] = True
        return handle, x.n, x.p

    frozen = freeze_design(x, private=private, copies=copies)
    if not frozen.structured:
        raise ValueError("Unsupported structured design layout or product range.")
    return frozen._core_design(), frozen.n, frozen.p
