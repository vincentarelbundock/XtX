"""Entrywise transforms of numeric components and factor contrasts."""
from dataclasses import replace

import numpy as np


def power(x, k):
    if isinstance(k, (int, float, np.number)) and k > 0 and np.isfinite(k) and float(k).is_integer():
        return transform(x, lambda a: a ** k, float(k))
    return np.asarray(x) ** k


def _power_safe(a, exponent):
    """Bound every partial product, including tiny nonzero components."""
    from . import _core

    if a is None:
        return True
    v = np.abs(a)
    with np.errstate(over="ignore", invalid="ignore"):
        lo = np.min(v, initial=1., where=v != 0)
        hi = np.max(v, initial=1.)
        return _core.safe_scale(np.maximum(hi, 1. / lo) ** exponent)


def transform(x, fun, exponent=1):
    from ._algebra import DesignColumns
    from ._design import Design

    base = x._parent if isinstance(x, DesignColumns) else x
    if not isinstance(base, Design) or base._structure is None:
        return fun(np.asarray(x))

    # A representable interaction may become Inf * 0 when its factors
    # are powered independently. In that case form the actual entries first.
    structure = base._structure
    scale = base._scale
    if exponent > 1:
        for t in structure.terms:
            degree = len(t.components) + (scale is not None)
            if degree > 1 and not all(_power_safe(c.values if c.kind == "n" else c.contrast, exponent * degree)
                                      for c in t.components):
                return fun(np.asarray(x))
        if scale is not None:
            degree = 1 + max((len(t.components) for t in structure.terms), default=0)
            if degree > 1 and not _power_safe(scale, exponent * degree):
                return fun(np.asarray(x))

    def mapped(c):
        # Formulaic's original dtype can be narrower than the transformed values.
        dtypes = [np.dtype(float)] * len(c.names)
        if c.kind == "n":
            return replace(c, values=np.asfortranarray(fun(c.values)), dtypes=dtypes)
        if c.cmap is None:
            return replace(c, contrast=np.asfortranarray(fun(c.contrast)), dtypes=dtypes)
        return c

    terms = [replace(t, components=[mapped(c) for c in t.components]) for t in structure.terms]
    result = Design(structure=replace(structure, terms=terms, spec=None))
    if scale is not None:
        result = result * fun(scale)
    return result[:, x._cols] if isinstance(x, DesignColumns) else result


def multiply_matrix(x, matrix):
    """Keep indicator terms by gathering the multiplier of each row's active column."""
    from . import _core, _ops
    from ._design import Design
    from ._structure import Component

    def dense():
        out = np.empty(x.shape, dtype=np.result_type(np.float64, matrix.dtype))
        for i, j, block in _ops.dense_chunks(x):
            np.multiply(block, matrix[i:j], out=out[i:j])
        return out

    if type(matrix) is not np.ndarray or matrix.dtype.kind not in "biuf" or matrix.dtype.itemsize > 8:
        return np.asarray(x) * matrix
    s = x._structure
    if s is None or not any(c.kind == "f" for t in s.terms for c in t.components):
        return dense()
    # Every structural zero matters when multiplied by infinity or NaN.
    if (not x._verdict() or (x._scale is not None and not _core.safe_scale(x._scale))
            or not _core.all_finite(matrix.ravel(order="K"))):
        return dense()
    rows = np.arange(x.n)
    terms = []
    for j, t in enumerate(s.terms):
        factors = []
        active, stride, value = 0, 1, 1.
        for c in t.components:
            if c.kind == "n":
                if c.values.shape[1] != 1:
                    return dense()
                value = value * c.values[:, 0]
            else:
                if c.cmap is None:
                    return dense()
                factors.append(c)
                # The first factor varies fastest. A reference level can
                # use any finite slope because its indicators are all zero.
                active = active + stride * np.maximum(c.cmap[c.codes - 1], 0)
                stride *= len(c.names)
        if len(factors) >= 31:  # One slot for the new slope (SMAXC - 1).
            return dense()
        if x._scale is not None:
            value = value * x._scale
        with np.errstate(over="ignore"):
            slope = value * matrix[rows, t.off + active]
        if not _core.all_finite(slope):
            return dense()
        var = s.nvar + j
        factors.append(Component("n", var, str(var), [str(var)], values=slope[:, None], dtypes=[slope.dtype]))
        terms.append(replace(t, components=factors))
    return Design(structure=replace(s, terms=terms, nvar=s.nvar + len(terms), spec=None))


def bind(xs):
    """Combine term layouts, giving each input its own variable numbers."""
    from ._design import Design
    from ._numpy import MatrixProtocol, floats
    from ._structure import Component, Structure, Term

    if not any(isinstance(x, MatrixProtocol) for x in xs):
        return np.column_stack(xs)
    terms, names = [], []
    nvar = 0
    n = next(x.shape[0] for x in xs if isinstance(x, MatrixProtocol))
    for x in xs:
        if isinstance(x, Design) and x._structure is not None and x._scale is None:
            if x.n != n:
                raise ValueError("All columns must have the same number of rows.")
            for t in x._structure.terms:
                comps = [replace(c, var=c.var+nvar) for c in t.components]
                terms.append(Term(len(names), t.names, comps))
                names.extend(t.names)
            nvar += x._structure.nvar
        else:
            a = floats(x)
            if a.ndim == 1:
                a = a[:, None]
            if a.ndim != 2 or a.shape[0] != n:
                raise ValueError("All columns must have the same number of rows.")
            labels = list(x.columns) if isinstance(x, Design) else [f"x{len(names)+j}" for j in range(a.shape[1])]
            c = Component("n", nvar, str(nvar), labels, values=a.copy(order="F"), dtypes=[a.dtype]*len(labels))
            terms.append(Term(len(names), labels, [c]))
            names.extend(labels)
            nvar += 1
    return Design(structure=Structure(terms, names, n, nvar, None, None))
