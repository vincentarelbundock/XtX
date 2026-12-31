"""Entrywise transforms of numeric components and factor contrasts."""
from dataclasses import replace

import numpy as np


def power(x, k):
    if isinstance(k, (int, float, np.number)) and k > 0 and np.isfinite(k) and float(k).is_integer():
        return transform(x, lambda a: a ** k)
    return np.asarray(x) ** k


def transform(x, fun):
    from ._algebra import DesignColumns
    from ._design import Design

    if isinstance(x, DesignColumns):
        return transform(x._parent, fun)[:, x._cols]
    if not isinstance(x, Design) or x._structure is None:
        return fun(np.asarray(x))

    def mapped(c):
        if c.kind == "n":
            return replace(c, values=np.asfortranarray(fun(c.values)))
        if c.cmap is None:
            return replace(c, contrast=np.asfortranarray(fun(c.contrast)))
        return c

    terms = [replace(t, components=[mapped(c) for c in t.components]) for t in x._structure.terms]
    result = Design(structure=replace(x._structure, terms=terms))
    return result if x._scale is None else result * fun(x._scale)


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
