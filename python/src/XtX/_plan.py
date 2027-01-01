"""Compile source-defined row expressions and execute bound reductions."""
from __future__ import annotations

from threading import Lock
from typing import NamedTuple

import numpy as np

from . import _core
from ._design import Design
from ._options import n_threads
from ._remote import RemoteDesign
from ._structure import _immutable

KIND, TYPE, _PACKETS = _core.plan_names()


class GraphBuilder:
    """External operands count down from -1. Operations count up from zero."""

    def __init__(self):
        self.about = []
        self.constants = {}
        self.records = {}

    def placeholder(self, *, design=False):
        self.about.append(TYPE["design" if design else "vector"])
        return -len(self.about)

    def number(self, x):
        key = repr(x)  # Preserve the sign of zero.
        if key not in self.constants:
            self.about.append(TYPE["scalar"])
            self.constants[key] = -len(self.about)
        return self.constants[key]

    def literals(self):
        return tuple(map(float, self.constants))

    def emit(self, op, *inputs):
        return self.records.setdefault((KIND[op], *inputs), len(self.records))

    def plan(self, outputs):
        graph = [i for row in self.records for i in row]
        packet, positions = _core.plan(graph, self.about)
        program = decode_rows(packet)
        slots = {}
        for name, node in outputs.items():
            if not 0 <= node < len(positions) or not 0 <= positions[node] < len(program.results):
                raise ValueError("Missing compiled reduction for " + name)
            slots[name] = positions[node]
        return slots, program


class FixedColumn:
    """A private snapshot shared by every binding of this fixed input."""

    __slots__ = ("_data", "_pending")

    def __init__(self, frozen):
        self._data = frozen
        self._pending = None if type(frozen) is np.ndarray and frozen.dtype == np.float64 else Lock()

    def resolve(self):
        # Only a requested output can trigger conversion. NumPy may release
        # the GIL while casting, so publish the new buffer before retiring
        # the lock and discard the original payload and mask on success.
        pending = self._pending
        if pending is not None:
            with pending:
                if self._pending is not None:
                    self._data = _immutable(_row_operand(self._data))
                    self._pending = None
        return self._data


def _row_operand(x):
    if not isinstance(x, np.ndarray):
        return x.resolve() if isinstance(x, FixedColumn) else float(x)
    if np.ma.isMaskedArray(x):
        x = np.ma.asarray(x, dtype=np.float64).filled(np.nan)
    return np.ascontiguousarray(x, dtype=np.float64).reshape(-1)


def _borrow(d):
    """Bind the local design of a single ordinary row instruction."""
    if not isinstance(d, Design) or d._scale is not None or not d.n or not d.p:
        return None
    matrix = d._matrix_view()
    if matrix is not None and matrix.flags.f_contiguous:
        return (matrix,)
    # A borrowed column can change even through a read-only view.
    return (d._core_design(),) if d._verdict() else None


def unpack(records, widths, levels, values):
    """Grouped buffers and SQL frames both store Fortran-flat results per row."""
    out = [] if levels is None else [levels]
    start = 0
    for i, (_, left, right, *_) in enumerate(records):
        p = widths[left] if left >= 0 else 1
        q = widths[right] if right >= 0 else 1
        stop = start + p * q
        x = values[:, start:stop] if isinstance(values, np.ndarray) else values[i]
        if left < 0:
            x = x[:, 0]
        elif right >= 0:
            x = x.reshape(len(x), q, p).swapaxes(1, 2)
        out.append(x[0] if levels is None else x)
        start = stop
    return tuple(out)


class RowProgram(NamedTuple):
    designs: tuple[int, ...]
    inputs: tuple[int, ...]
    results: np.ndarray
    ops: np.ndarray

    def dependencies(self, records):
        """Live design and input slots for these reductions."""
        return _core.row_dependencies(len(self.designs), len(self.inputs), self.ops, records)

    def products(self, selected):
        """Number just the grouped tables used by the selected outer products."""
        records = self.results[selected, :]
        tables = {}
        for pair in records[:, 1:3]:
            for side in (0, 1):
                source = self.designs[pair[side]]
                pair[side] = tables.setdefault(source, len(tables))
        return list(tables), self._replace(designs=tuple(tables), results=records)

    def execute(self, matrices, get, threads, selected=None, groups=(), finish=None,
                *, sources=(), shapes=(), ordinary=False, layout_cache=None):
        """Select reductions once for both backends, including grouped products."""
        if finish is not None:
            selected, finish = finish.products(selected)
        records = self.results if selected is None else self.results[selected, :]
        if matrices and isinstance(matrices[0], RemoteDesign):
            from ._row_sql import execute

            return execute(self.ops, matrices, tuple(get(i) for i in self.inputs), records,
                           groups, finish, sources)
        # Retain every slot and width so output selection cannot move
        # numerical block boundaries. Only live operands supply data.
        if len(records) < len(self.results):
            active, live = self.dependencies(records)
            if shapes:
                matrices = tuple(x if use else shape for x, use, shape in zip(matrices, active, shapes))
            inputs = tuple(_row_operand(get(i)) if needed else None for i, needed in zip(self.inputs, live))
        else:
            inputs = tuple(_row_operand(get(i)) for i in self.inputs)
        extra = groups[:2] or (None, 1)
        values = _core.tile_expr(matrices, inputs, self.ops, records, threads, *extra, ordinary, layout_cache)
        if values is None or len(groups) <= 2:  # ungrouped or raw grouped matrices
            return values
        if finish is not None:
            return finish.execute(values, None, threads)
        from ._groups import _copy_labels

        _, _, levels, widths = groups
        return unpack(records, widths, _copy_labels(levels), values)


def primitive(X, op, value):
    """A single instruction on one ordinary local design."""
    matrices = _borrow(X)
    if matrices is None:
        return None
    if op == "quadratic":
        value = value.ravel(order="F")
    ans = _PRIMITIVES[op].execute(matrices, lambda _: value, n_threads(), ordinary=True)
    return None if ans is None else ans[0]


def decode_rows(ids):
    """Design and input references, one record per reduction, then row instructions."""
    nd, nc, nr, *rest = ids
    end = nd + nc
    records = np.asarray(rest[end:], dtype=np.intc)
    return RowProgram(tuple(rest[:nd]), tuple(rest[nd:end]), records[:4 * nr].reshape(nr, 4),
                      records[4 * nr:].reshape(-1, 3))


_PRIMITIVES = {name: decode_rows(packet) for name, packet in _PACKETS.items()}
