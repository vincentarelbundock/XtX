"""Shared representation and construction of an in-memory design."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace
from math import prod
from typing import Any

import numpy as np


def _byte_backed(a):
    # A read-only view of mutable data still has a writable sibling.
    return (type(a) is np.ndarray and type(a.base) is bytes and len(a.base) == a.nbytes
            and a.flags.f_contiguous and a.flags.aligned and not a.flags.writeable)


def _immutable(a):
    """Keep column-major values in immutable bytes with independent shape and strides."""
    a = np.asarray(a)
    if a.dtype.hasobject:
        raise TypeError("Expected numeric storage.")
    data = a.base if _byte_backed(a) else a.tobytes(order="F")
    return np.ndarray(a.shape, dtype=a.dtype, buffer=data, order="F")


@dataclass
class Component:
    """One component of a term: a categorical factor or a numeric factor."""

    kind: str  # "f" or "n"
    var: int  # index of the factor among the design's variables
    expr: str
    names: list[str]
    codes: np.ndarray | None = None  # int32, 1-based (0: missing)
    contrast: np.ndarray | None = None  # levels x columns, float64, Fortran (None with cmap)
    levels: list[Any] | None = None
    values: np.ndarray | None = None  # n x columns, float64, Fortran
    dtypes: list[np.dtype] = field(default_factory=list)  # of formulaic's encoded columns
    cmap: np.ndarray | None = None  # int32: the column of each level's single 1 (-1: none), for contrast
    borrowed: bool = True  # unknown provenance unless built from private buffers

    @property
    def nrc(self) -> int:
        """The rows of the contrast table: the levels."""
        return len(self.cmap) if self.cmap is not None else self.contrast.shape[0]

    def dense_contrast(self) -> np.ndarray:
        """The contrast table (built from the index map, when there is one)."""
        if self.cmap is None:
            return self.contrast
        table = np.zeros((len(self.cmap), len(self.names)), dtype=np.float64, order="F")
        rows = np.flatnonzero(self.cmap >= 0)
        table[rows, self.cmap[rows]] = 1.0
        return table

    def core_contrast(self) -> Any:
        """The contrasts as the core takes them: the table, or (index map, columns)."""
        return self.contrast if self.cmap is None else (self.cmap, len(self.names))

    def column_dtypes(self, output: str) -> list[np.dtype]:
        """The dtypes of formulaic's encoded columns for an output: a
        categorical factor's dummies are floats in a sparse matrix."""
        if output == "sparse" and self.kind == "f":
            return [np.dtype(np.float64)] * len(self.names)
        return self.dtypes


def kron_contrasts(fac: list[Component]) -> Any:
    """The Kronecker product of the contrasts of the factors `fac` (the first varying fastest): (index map, columns)
    when every factor has an index map, else the dense table."""
    if len(fac) == 1 and fac[0].cmap is not None:
        return fac[0].cmap, len(fac[0].names)  # (not a copy)
    if fac and all(c.cmap is not None for c in fac):
        m, k = np.zeros(1, dtype=np.int64), 1
        for c in fac:  # (kron(C2, C1): row a2 L1 + a1, column j2 k1 + j1)
            a = c.cmap.astype(np.int64)
            m = np.where((a[:, None] >= 0) & (m[None, :] >= 0), a[:, None] * k + m[None, :], -1).ravel()
            k *= len(c.names)
        return m.astype(np.int32), k
    C = np.ones((1, 1))
    for c in fac:
        C = np.kron(np.asarray(c.dense_contrast(), dtype=np.float64), C)
    return np.asfortranarray(C)


@dataclass
class Term:
    """One scoped term: its first column, its columns and its components."""

    off: int
    names: list[str]
    components: list[Component] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.names)

    def column_dtypes(self, output: str) -> list[np.dtype]:
        """formulaic's dtypes of the columns: the type of the product of
        the factors' columns, in the order of the names."""
        if not self.components:
            # the intercept: ones, integer in a sparse matrix
            return [np.dtype(np.int64 if output == "sparse" else np.float64)]
        if len(self.components) > 1 and any(c.kind == "n" for c in self.components):
            # XtX multiplies numeric variables in float64 (no wraparound or
            # float32 rounding of narrow dtypes, unlike formulaic)
            return [np.dtype(np.float64)] * self.count
        # formulaic multiplies the product by the scale (1): booleans become
        # integers
        return [
            np.result_type(np.result_type(*p[::-1]), np.int64) if np.result_type(*p) == np.bool_
            else np.result_type(*p[::-1])
            for p in itertools.product(*(c.column_dtypes(output) for c in reversed(self.components)))
        ]

    def core(self) -> tuple:
        comps = []
        for c in self.components:
            if c.kind == "f":
                comps.append(("f", c.var, c.codes, c.core_contrast()))
            else:
                comps.append(("n", c.var, c.values))
        return (self.off, self.count, comps)


@dataclass
class Structure:
    terms: list[Term]
    names: list[str]
    n: int
    nvar: int
    spec: Any
    index: Any
    backend: Any = None  # narwhals' implementation of the data, if narwhals encoded it
    data: Any = None  # the data the design was built from (by reference: D.column() reads it)
    kept: Any = None  # positions in `data` of the rows the design kept (na_action drops others), or None for all
    context: Any = None  # the extra names of the formula, which D.column() expressions see

    borrowed: bool = field(init=False)

    def __post_init__(self):
        # Seal each private buffer once, even for terms sharing only some
        # of their components. Row gathers and stacked batches enter here too.
        copies = {}
        self.borrowed = False
        for t in self.terms:
            for c in t.components:
                if c.borrowed:
                    self.borrowed = True
                    continue
                for name in ("values", "codes", "cmap", "contrast"):
                    a = getattr(c, name)
                    if a is not None and not _byte_backed(a):
                        if id(a) not in copies:
                            copies[id(a)] = _immutable(a)
                        setattr(c, name, copies[id(a)])

    def __setstate__(self, state):
        # Pickling an array need not preserve its immutable backing.
        self.__dict__.update(state)
        self.__post_init__()

    def map_components(self, transform, **metadata):
        """Preserve components shared across several terms."""
        memo = {}

        def mapped(c):
            if id(c) not in memo:
                memo[id(c)] = transform(c)
            return memo[id(c)]

        terms = [replace(t, components=[mapped(c) for c in t.components]) for t in self.terms]
        return replace(self, terms=terms, **metadata)

    @property
    def numeric_only(self) -> bool:
        return all(c.kind == "n" for t in self.terms for c in t.components)

    def column_dtypes(self, output: str) -> list[np.dtype]:
        return [dt for t in self.terms for dt in t.column_dtypes(output)]


class Builder:
    """Register variables and assemble terms in the order supplied by the frontend.

    A variable has one ID across terms but may have several encodings, e.g.
    full and reduced contrasts. Only identical encodings share a component.
    """

    def __init__(self, n: int):
        if not 0 <= n <= np.iinfo(np.int32).max:
            raise ValueError("Invalid row count.")
        self.n = n
        self._variables = {}
        self._components = {}
        self.terms = []
        self.names = []

    def get(self, key, variant=None) -> Component | None:
        return self._components.get((key, variant))

    def _register(self, key, variant, kind, names, expr, dtypes, **arrays):
        var = self._variables.setdefault(key, len(self._variables))
        if dtypes is None:
            dtypes = [np.dtype(float)] * len(names)
        c = Component(kind, var, str(var) if expr is None else expr, names, dtypes=dtypes, **arrays)
        self._components[key, variant] = c
        return c

    def numeric(self, key, columns, *, variant=None, names=None, expr=None, dtypes=None, owned=False):
        if names is None:
            names = [""] * len(columns)
        if len(columns) != len(names) or any(a.shape != (self.n,) for a in columns):
            raise ValueError("Expected one numeric vector per component column.")
        borrowed = False
        if len(columns) == 1 and not owned:
            # Match the native descriptor's alignment requirement. Otherwise
            # its cached aligned copy could disagree with the borrowed values.
            values = np.require(columns[0][:, None], dtype=np.float64, requirements=["F", "A"])
            borrowed = np.may_share_memory(values, columns[0])
        else:
            # Pack straight into the permanent column-major buffer.
            data = b"".join(np.ascontiguousarray(col, dtype=np.float64) for col in columns)
            values = np.ndarray((self.n, len(columns)), dtype=np.float64, buffer=data, order="F")
        return self._register(key, variant, "n", names, expr, dtypes, values=values, borrowed=borrowed)

    def factor(self, key, codes, names, *, variant=None, expr=None, dtypes=None, levels=None,
               cmap=None, contrast=None):
        if codes.shape != (self.n,) or (cmap is None) == (contrast is None):
            raise ValueError("Expected one code per row and one contrast encoding.")
        if cmap is not None:
            if cmap.ndim != 1:
                raise ValueError("Expected a one-dimensional contrast map.")
            cmap = np.ascontiguousarray(cmap, dtype=np.int32)
        else:
            if contrast.ndim != 2 or contrast.shape[1] != len(names):
                raise ValueError("Expected one contrast column per name.")
            contrast = np.asfortranarray(contrast, dtype=np.float64)
        # Both frontends create fresh factor codes and contrast encodings.
        return self._register(key, variant, "f", names, expr, dtypes, levels=levels, cmap=cmap, borrowed=False,
                              contrast=contrast, codes=np.ascontiguousarray(codes, dtype=np.int32))

    def add(self, names: list[str], components: list[Component]) -> None:
        if len(names) != prod(len(c.names) for c in components):
            raise ValueError("Term names must match the product of the component widths.")
        self.terms.append(Term(len(self.names), names, components))
        self.names.extend(names)

    def finish(self, *, index, spec=None, **metadata) -> Structure:
        return Structure(self.terms, self.names, self.n, len(self._variables), spec, index, **metadata)
