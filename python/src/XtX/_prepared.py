"""Private experiment with one local design and one stage of row reductions."""

from collections.abc import Mapping, Sequence
from copy import deepcopy

import numpy as np

from . import _core
from ._design import Design
from ._numpy import unwrap
from ._options import n_threads


def _names(value, what):
    if isinstance(value, str):
        value = (value,)
    if not isinstance(value, Sequence) or not all(isinstance(x, str) and x and "\0" not in x for x in value):
        raise ValueError(f"{what} must contain nonempty names without embedded null characters.")
    return tuple(value)


def _column(value, length, name):
    if isinstance(value, (np.ndarray, tuple, list)):
        a = np.asanyarray(value)
        if a.dtype.kind in "biuf" and a.shape in ((length,), (length, 1)):
            return a
    raise ValueError(f"Input {name!r} must be a numeric vector or single column of length {length}.")


def _bind(a):
    """Convert only live operands, preserving missing values for the core's checks."""
    if type(a) is float:  # Literal from the compiler.
        return a
    if np.ma.isMaskedArray(a):
        a = a.astype(np.float64, copy=False).filled(np.nan)
    a = np.asarray(a, dtype=np.float64)
    return a if a.ndim == 1 else a[:, 0]


def _freeze(a):
    # A subclass can override copy(). Own both the payload and any mask.
    data = np.array(a, copy=True, subok=False)
    if np.ma.isMaskedArray(a):
        return np.ma.array(data, mask=np.array(np.ma.getmask(a), copy=True), copy=False)
    return data


def _snapshot(X):
    x = unwrap(X)
    if isinstance(x, Design) and x._scale is None and x._dense is not None:
        x = x._dense
    if isinstance(x, np.ndarray):
        if x.ndim != 2 or x.dtype.kind not in "biuf" or not all(x.shape):
            raise ValueError("X must be a nonempty numeric matrix.")
        if np.ma.isMaskedArray(x) and np.any(np.ma.getmask(x)):
            raise ValueError("X has missing entries.")
        matrix = np.array(x, dtype=np.float64, order="F", copy=True)
        if not _core.safe_product(matrix):
            raise ValueError("Non-finite design entries or unsupported product range.")
        return matrix, *matrix.shape
    if not isinstance(x, Design) or x._scale is not None or x._structure is None:
        raise TypeError("Expected a plain local design or numeric matrix.")
    if not x.n or not x.p:
        raise ValueError("X must have at least one row and one column.")
    # Copy only the arrays and descriptors the core will read. deepcopy
    # preserves component sharing across terms, without retaining the source
    # frame, formula context, or a verdict cached before a caller edit.
    terms = deepcopy([term.core() for term in x._structure.terms])
    design = _core.Design(x.n, x.p, terms)
    if _core.struct_ok(design, _core.TABLE_CAP) != 1:
        raise ValueError("Unsupported structured design layout or product range.")
    return design, x.n, x.p


def prepare(spec, X, fixed=None, coefficients="b", rows=()):
    """Compile a reduction specification and snapshot X and fixed row vectors.

    Bind every changing input by name at each invocation. A string or sequence
    of output names selects a subset. The default is all in declaration order.
    """
    if not isinstance(spec, str):
        raise ValueError("Expected a single specification string.")
    fixed = {} if fixed is None else fixed
    if not isinstance(fixed, Mapping):
        raise ValueError("Fixed inputs must be a mapping of names to row vectors.")
    fixed_names = _names(tuple(fixed), "Fixed inputs")
    coefficients = _names(coefficients, "Coefficients")
    if len(coefficients) != 1:
        raise ValueError("Declare one coefficient name.")
    beta = coefficients[0]
    rows = _names(rows, "Rows")
    dynamic = coefficients + rows
    if "outputs" in dynamic:
        raise ValueError("The name 'outputs' is reserved for output selection.")
    outputs, literals, variants = _core.recipe_compile(spec, beta, fixed_names + rows)
    matrix, n, p = _snapshot(X)
    frozen = tuple(_freeze(_column(fixed[k], n, k)) for k in fixed_names)
    # tile_expr returns (Gram, transpose, sum), in reverse kind order.
    slots = {name: 2 - kind for name, kind in outputs}
    bits = {name: 1 << i for i, name in enumerate(slots)}
    labels = tuple(slots)

    def step(*, outputs=None, **values):
        if len(values) != len(dynamic) or any(k not in values for k in dynamic):
            raise ValueError("Supply each dynamic input once by name: " + ", ".join(dynamic))
        names = labels if outputs is None else _names(outputs, "Outputs")
        if not names or len(set(names)) != len(names) or any(k not in slots for k in names):
            raise ValueError("Select distinct output names from " + ", ".join(labels))
        mask = sum(bits[k] for k in names)
        ops, active, uses_beta, g, h, total = variants[mask - 1]
        b = _column(values[beta], p, beta)
        inputs = frozen + tuple(_column(values[k], n, k) for k in rows) + literals
        args = tuple(_bind(inputs[i]) for i in active)
        result = _core.tile_expr(matrix, _bind(b) if uses_beta else None, ops, args, g, h, total, n_threads(), True)
        if result is None:
            raise ValueError("Prepared evaluation failed: non-finite value, arithmetic domain error "
                             "or unsupported product range.")
        return {k: result[slots[k]] for k in names}

    return step
