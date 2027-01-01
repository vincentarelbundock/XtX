"""Shared representation and construction of an in-memory design."""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace
from math import prod
from typing import Any, NamedTuple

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


class _Slot(NamedTuple):
    var: int
    kind: str
    width: int  # numeric columns, or the partition's code domain


class _Encoding(NamedTuple):
    width: int
    mapped: bool
    data: bytes  # immutable column-major table, or level-to-column map

    def array(self, domain):
        if self.mapped:
            return np.ndarray(domain, dtype=np.int32, buffer=self.data)
        return np.ndarray((domain, self.width), dtype=np.float64, buffer=self.data, order="F")

    @classmethod
    def bind(cls, c, previous=None):
        mapped = c.cmap is not None
        table = c.cmap if mapped else c.contrast
        data = table.base if _byte_backed(table) else table.tobytes(order="F")
        if (previous is not None and previous.mapped == mapped and previous.width == len(c.names)
                and previous.data == data):
            encoding = previous
        else:
            encoding = cls(len(c.names), mapped, data)
        # Let the formula adapter and the core share the immutable table.
        if table.base is not encoding.data:
            if mapped:
                c.cmap = encoding.array(c.nrc)
            else:
                c.contrast = encoding.array(c.nrc)
        return encoding


class _Block(NamedTuple):
    off: int
    width: int
    inputs: tuple[tuple[_Slot, _Encoding | None], ...]  # ordered row product, empty for a constant


@dataclass(eq=False)
class _Buffer:
    array: np.ndarray
    borrowed: bool
    scan: Any = field(default=None, repr=False)  # opaque, only for immutable bytes


class Schema(NamedTuple):
    """The numerical description, independent of rows, labels and formula state."""

    slots: tuple[_Slot, ...]
    blocks: tuple[_Block, ...]

    @classmethod
    def compile(cls, terms, previous):
        """Verify the old layout while binding. Compile only changed blocks."""
        slots, encodings, blocks = {}, {}, []
        old = previous.blocks if previous else ()

        def part(c, prior):
            v = c.var
            width = c.nrc if c.kind == "f" else len(c.names)
            if v not in slots:
                if prior and prior[0] == (v, c.kind, width):
                    slots[v] = prior[0]
                else:
                    slots[v] = _Slot(v, c.kind, width)
            slot = slots[v]
            if slot.kind != c.kind or slot.width != width:
                raise ValueError("Inconsistent slot type or code domain.")
            if c.kind == "n":
                return slot, None
            if id(c) not in encodings:
                encodings[id(c)] = _Encoding.bind(c, prior[1] if prior else None)
            return slot, encodings[id(c)]

        for i, term in enumerate(terms):
            block = old[i] if i < len(old) else None
            prior = block.inputs if block else ()
            inputs = tuple(part(c, prior[j] if j < len(prior) else None) for j, c in enumerate(term.components))
            if block != (term.off, term.count, inputs):
                block = _Block(term.off, term.count, inputs)
            blocks.append(block)
        blocks = tuple(blocks)
        return previous if previous is not None and old == blocks else cls(tuple(slots.values()), blocks)

    def core(self, buffers, rows=None):
        """Resolve each slot once against this binding for the native descriptor."""
        args = {}
        for slot in self.slots:
            a = buffers[slot.var].array
            if rows is not None:
                a = np.asfortranarray(a[rows])
            args[slot.var] = (slot.kind, slot.var, a)

        encodings = {}

        def operand(slot, encoding):
            if encoding is None:
                return args[slot.var]
            if id(encoding) not in encodings:
                table = encoding.array(slot.width)
                encodings[id(encoding)] = (table, encoding.width) if encoding.mapped else table
            return (*args[slot.var], encodings[id(encoding)])

        return [(b.off, b.width, [operand(*part) for part in b.inputs]) for b in self.blocks]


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

    schema: Schema | None = field(default=None, repr=False)
    buffers: dict[int, _Buffer] = field(default_factory=dict, repr=False)
    borrowed: bool = field(init=False)

    def __post_init__(self):
        # A variable occupies one slot even when several blocks encode it
        # differently. Only the frontend can establish that shared identity.
        if isinstance(self.index, np.ndarray) and self.index.dtype.kind in "iu":
            self.index = _immutable(self.index)
        if self.kept is not None and not _byte_backed(self.kept):
            self.kept = _immutable(self.kept)
        previous, self.buffers = self.buffers, {}
        sources = {}
        for t in self.terms:
            for c in t.components:
                v = c.var
                a = c.codes if c.kind == "f" else c.values
                if v not in self.buffers:
                    if a.shape != ((self.n,) if c.kind == "f" else (self.n, len(c.names))):
                        raise ValueError("Input dimensions do not match the design.")
                    sources[v] = a
                    if not c.borrowed and not _byte_backed(a):
                        a = _immutable(a)
                    old = previous.get(v)
                    if old is None or a is not old.array or c.borrowed != old.borrowed:
                        old = _Buffer(a, c.borrowed)
                    self.buffers[v] = old
                buf = self.buffers[v]
                if a is not sources[v] and a is not buf.array:
                    raise ValueError("One variable cannot bind different input buffers.")
                if c.kind == "f":
                    c.codes = buf.array
                else:
                    c.values = buf.array
        self.schema = Schema.compile(self.terms, self.schema)
        self.borrowed = any(b.borrowed for b in self.buffers.values())

    def core(self, rows=None):
        return self.schema.core(self.buffers, rows)

    def native(self):
        """Keep numerical facts with the buffers shared across descriptors."""
        from . import _core

        scans = [None] * self.nvar
        for v, buf in self.buffers.items():
            scans[v] = buf.scan
        descriptor = _core.Design(self.n, len(self.names), self.core(), scans)
        for v, buf in self.buffers.items():
            if not buf.borrowed:
                buf.scan = scans[v]
        return descriptor

    def map_buffers(self, transform, **metadata):
        """Gather or capture each input once. The result owns its buffers."""
        arrays = {v: transform(b) for v, b in self.buffers.items()}

        def mapped(c):
            if c.kind == "f":
                return replace(c, codes=arrays[c.var], borrowed=False)
            return replace(c, values=arrays[c.var], borrowed=False)

        return self.map_components(mapped, **metadata)

    def __getstate__(self):
        # Terms already contain the arrays. Native scans belong only to
        # the current immutable bindings and must not cross serialization.
        return dict(self.__dict__, buffers={})

    def __setstate__(self, state):
        if not isinstance(state.get("schema"), Schema):
            raise ValueError("Unsupported XtX design layout. Rebuild the design before saving it again.")
        # Pickling an array need not preserve its immutable backing.
        self.__dict__.update(state, buffers={})
        self.__post_init__()

    def map_components(self, transform, **metadata):
        """Preserve components shared across several terms."""
        memo = {}

        def mapped(c):
            key = (c.var, id(c) if c.kind == "f" else None)
            if key not in memo:
                memo[key] = transform(c)
            return memo[key]

        terms = [replace(t, components=[mapped(c) for c in t.components]) for t in self.terms]
        return replace(self, terms=terms, **metadata)

    @property
    def numeric_only(self) -> bool:
        return all(s.kind == "n" for s in self.schema.slots)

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
        # Numeric variants can have different columns. Encodings of one
        # categorical variable instead refer to a single partition.
        slot = (kind, key, variant if kind == "n" else None)
        var = self._variables.setdefault(slot, len(self._variables))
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
        if len(columns) == 1 and columns[0].dtype == np.float64 and _byte_backed(columns[0]):
            values = np.ndarray((self.n, 1), dtype=np.float64, buffer=columns[0].base, order="F")
        elif len(columns) == 1 and not owned:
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
