"""Local buffers borrowed for a call or owned for repeated use."""

import numpy as np

from . import _core
from ._design import Design, _map_scales
from ._numpy import unwrap
from ._structure import _immutable


def _freeze(a):
    # Strip subclasses and own both the payload and any mask.
    data = _immutable(a)
    if np.ma.isMaskedArray(a):
        return np.ma.array(data, mask=_immutable(np.ma.getmask(a)), copy=False)
    return data


def _view(a):
    """Identity within one freeze operation, while the sources are live."""
    return a.__array_interface__["data"][0], a.dtype, a.shape, a.strides


def _same_rows(out, source):
    """A private copy of columns keeps every positional constraint on its rows."""
    out._row_origin = source._row_origin
    out._row_selection = source._row_selection
    out._row_source = source._row_source
    out._other_orders = source._other_orders
    return out


def freeze_design(x, *, copies=None):
    """Capture the values needed by a QR, a row operator or a bound function.

    Reuse immutable columns. Copy borrowed values once per distinct view
    across terms and operands.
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

    if isinstance(x, DesignColumns):
        return DesignColumns(freeze_design(x._parent, copies=copies), x._cols)
    if isinstance(x, DesignCombination):
        parts = [(freeze_design(d, copies=copies), _map_scales(s, capture)) for d, s in x._parts]
        return DesignCombination(parts, _map_scales(x._outer, capture), _checked=True)

    if x._owns_storage():
        if x._scale is None:
            return x
        out = x._unscaled()
    elif x._structure is not None:
        out = Design(structure=x._structure.map_buffers(
            lambda b: capture(b.array) if b.borrowed else b.array,
            index=vars(x).get("index"), data=None, kept=None, context=None))
        _same_rows(out, x)
        if "index" not in vars(x):
            del out.index
        elif x.index is not None and x.index is x._positions:
            out._positions = out.index
    else:
        out = x._unscaled()
        out._dense = capture(x._dense)
        out._shared = False
        out._cache = {}
    out._scale = _map_scales(x._scale, capture)
    return out


def _dense_snapshot(x, copies, *, active=True):
    if x.ndim != 2 or x.dtype.kind not in "biuf" or not all(x.shape):
        raise ValueError("X must be a nonempty numeric matrix.")
    if not active:
        return x.shape
    if np.ma.isMaskedArray(x) and np.any(np.ma.getmask(x)):
        raise ValueError("X has missing entries.")
    matrix = np.asarray(x)
    key = ("dense", _view(matrix))
    if key not in copies:
        copies[key] = _core.prepare_dense(matrix)
    return copies[key]


def _snapshot(X, *, copies, active=True):
    """Keep data only if a selectable result needs them. Always keep the shape."""
    x = unwrap(X)
    if isinstance(x, np.ndarray):
        return _dense_snapshot(x, copies, active=active), *x.shape
    if not isinstance(x, Design) or x._scale is not None:
        raise TypeError("Expected a plain local design or numeric matrix.")
    if not x.n or not x.p:
        raise ValueError("X must have at least one row and one column.")
    if not active:
        return (x.n, x.p), x.n, x.p

    # A single numeric term is a dense block. Its native handle validates
    # the dense range once and retains immutable bytes without a value copy.
    matrix = x._matrix_view()
    if matrix is not None:
        handle = x._owned_cache("prepared_dense", _dense_snapshot, matrix, copies)
        if x._dense is not None and x._owns_storage():
            # The native capsule has already checked both properties.
            x._cache["bounded"] = x._cache["finite"] = True
        return handle, x.n, x.p

    frozen = freeze_design(x, copies=copies)
    # A row descriptor requires safe entries. Only term-pair kernels
    # need to fit the full table of every pair of factors.
    if not frozen._verdict():
        raise ValueError("Unsupported structured design layout or product range.")
    return frozen._core_design(), frozen.n, frozen.p
