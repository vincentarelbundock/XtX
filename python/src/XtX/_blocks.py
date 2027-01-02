"""Construct a design from compact blocks supplied by a formula frontend."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import replace
from itertools import groupby
from operator import index as integer

import numpy as np

from ._design import Design, _LocalMatrix, _scales
from ._numpy import floats
from ._storage import _view
from ._structure import Builder, Component, Structure, Term, _byte_backed, _immutable


def _runs(positions, width):
    # A term in the core is rectangular. Split only when the selected
    # numeric columns change between levels, preserving the column order.
    if width == 1:
        yield positions, (0,)
        return
    if positions[-1] < width:
        yield (0,), positions
        return
    groups = groupby(positions, key=lambda p: p // width)
    rows = ((code, tuple(p % width for p in ps)) for code, ps in groups)
    for indices, run in groupby(rows, key=lambda row: row[1]):
        yield tuple(code for code, _ in run), indices


def _partition(raw, positions, extent, grouped):
    """Compile one membership, even when its blocks select different levels."""
    if extent is not None:
        if positions and max(positions) >= extent:
            raise ValueError("A block selects a level outside its grouping or encoding table.")
        if extent > np.iinfo(np.int32).max:
            raise ValueError("Too many levels in a block.")
        if grouped:
            return raw, extent, None  # Groups already has private one-based codes.
        if raw.size and int(raw.max()) >= extent:
            raise ValueError("Every retained code must index a row of its encoding table.")
        return np.add(raw, 1, dtype=np.int32, casting="unsafe", order="C"), extent, None

    # A complete set of indicators or a single reference level can
    # use the original integer domain. One extra code covers any
    # unselected levels beyond the final indicator.
    highest = max(positions)
    if highest <= len(positions):
        domain = highest + 1
        if raw.size and int(raw.max()) >= domain:
            raw = np.minimum(raw, domain)
            domain += 1
        return np.add(raw, 1, dtype=np.int32, casting="unsafe", order="C"), domain, None

    # Sparse IDs (including hashes) need space proportional to the
    # requested columns. Compare as integers even above 2**53.
    levels = sorted(positions)
    table = np.asarray(levels, dtype=np.uint64)
    data = raw.astype(np.uint64, copy=False)
    at = np.minimum(np.searchsorted(table, data), len(levels) - 1)
    ids = np.where(table[at] == data, at, len(levels)).astype(np.int32)
    ids += 1
    return ids, len(levels) + 1, {v: i for i, v in enumerate(levels)}


def from_blocks(blocks, *, n: int | None = None, valid=None) -> Design:
    """Build a design from compact blocks without parsing a formula or expanding indicators.

    Supply the input row count ``n`` or a boolean vector ``valid`` selecting rows.
    Row indexes, when supplied, must agree. The design keeps the selected
    labels or, for unlabelled inputs, the retained zero-based positions.
    Each block is a mapping with ``names`` in output order and these optional
    entries (any other is an error):

    * ``values``: a sequence of numeric vectors, one per numeric column.
    * ``codes``: one nonnegative integer per row identifying its level,
      or a local :class:`Groups` whose retained rows all have a group. Supplying
      a grouping reuses its membership and level order.
    * ``encoding``: a numeric matrix with one row per level, indexed
      by the zero-based codes or by group order. Use this in place of
      ``positions`` for general contrasts. Each numeric column in
      ``values`` multiplies each encoding column, varying fastest.
    * ``positions``: increasing zero-based column positions to keep. By
      default these are 0 through len(names) - 1. With k numeric columns,
      position j selects numeric column j % k for level j // k, zero elsewhere.
    * ``factors``: an ordered sequence replacing the block's ``codes``, ``positions``
      and ``encoding`` for interactions. Each factor supplies ``codes`` and one
      of increasing level ``positions``, an ``encoding`` matrix or a ``map``.
      A map gives one zero-based column per level, with -1 for omitted
      levels. Columns may repeat. The width is the largest index plus one.
      Supply one name per combination of columns. Numeric columns vary
      fastest, then the first factor, then the second and so on.

    Masked numeric values become NaN. A masked code must be excluded
    by ``valid``, and the selection itself cannot have missing values.

    Without codes or factors, positions select numeric columns directly. Without values,
    use a single implicit column of ones, giving indicators or an intercept.
    Unselected levels produce zeros. Reuse arrays across blocks to share
    storage across different encodings. Contiguous float64 vectors can be borrowed, so do not mutate
    them while the design is in use. There is no formula or source data.

    >>> import XtX, numpy as np
    >>> x, g = np.array([2., 3., 4.]), np.array([0, 1, 2])
    >>> D = XtX.from_blocks([
    ...     dict(names=["1"]),
    ...     dict(names=["x"], values=[x]),
    ...     dict(names=["x:b", "x:c"], positions=[1, 2], codes=g, values=[x]),
    ... ], n=3)
    >>> np.asarray(D).tolist()
    [[1.0, 2.0, 0.0, 0.0], [1.0, 3.0, 3.0, 0.0], [1.0, 4.0, 0.0, 4.0]]
    >>> H = XtX.from_blocks([dict(names=["b0", "c0", "b1", "c1"], factors=[
    ...     dict(codes=g, positions=[1, 2]), dict(codes=[0, 1, 0], positions=[0, 1])
    ... ])], n=3)
    >>> np.asarray(H).tolist()
    [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
    """
    # Polars' __array__ also checks for strings. We only need numeric
    # vectors and masks. Keep Polars optional and let NumPy handle other inputs.
    pl = sys.modules.get("polars")
    series = getattr(pl, "Series", ())

    def array(v):
        if not isinstance(v, series):
            return np.asarray(v)
        try:
            return v.to_numpy()
        except pl.exceptions.InvalidOperationError:
            # NumPy has no 128-bit integer dtype. Convert numeric values
            # to the design's float64 representation before crossing over.
            if v.dtype not in (getattr(pl, "Int128", None), getattr(pl, "UInt128", None)):
                raise
            return v.cast(pl.Float64).to_numpy()

    from ._groups import Groups, _check_orders, _row_orders

    indexed = {id(o.index): o for o in _row_orders(valid)} if valid is not None else {}
    if valid is not None:
        if np.ma.isMaskedArray(valid) and np.ma.is_masked(valid):
            raise ValueError("`valid` must not contain masked entries.")
        valid = array(valid)
        if valid.ndim != 1 or valid.dtype.kind != "b" or (n is not None and len(valid) != n):
            raise ValueError("`valid` must be a boolean vector with one value per row"
                             f"{'' if n is None else f' ({n})'}, not {valid.dtype} values of shape {valid.shape}.")
        n = len(valid)
    if n is None or not 0 <= integer(n) <= np.iinfo(np.int32).max:
        raise ValueError("Give the number of rows, `n`, or the rows to keep as a boolean vector, `valid`.")
    index = None if valid is None or valid.all() else np.flatnonzero(valid)
    builder = Builder(integer(n) if index is None else len(index))
    buffers, requests, domains, extents, grouped = {}, [], {}, {}, set()
    orders = ()

    def register(vector, kinds, what):
        # Several columns of the same frame usually carry one index.
        for order in _row_orders(vector):
            indexed[id(order.index)] = order
        a = array(vector)
        if a.ndim != 1 or len(a) != n or a.dtype.kind not in kinds:
            raise ValueError(f"{what} per row ({n}), not {a.dtype} values of shape {a.shape}.")
        mask = np.ma.getmask(vector) if np.ma.isMaskedArray(vector) else np.ma.nomask
        if mask is np.ma.nomask:
            mask = None
        elif kinds == "iu":
            if (mask if index is None else mask[index]).any():
                raise ValueError("Retained rows cannot have masked `codes`.")
            mask = None
        # Keep both original views alive until construction finishes. Two
        # masks can make the same data represent different numerical inputs.
        key = (_view(a), None if mask is None else _view(mask))
        if key not in buffers:
            kept = a if index is None else a[index]
            if mask is not None:
                selected = mask if index is None else mask[index]
                kept = _immutable(floats(np.ma.array(kept, mask=selected, copy=False), what))
            buffers[key] = (kept, a, mask)
        return key

    def kept(key):
        return buffers[key][0]

    def membership(codes, levels, extent, k):
        nonlocal orders
        if isinstance(codes, Groups):
            codes._check_rows(n, orders)
            if extent is not None and codes.G != extent:
                raise ValueError(f"`blocks[{k}]`: `encoding` must have one row per group.")
            raw = codes._sum_codes() if index is None else codes.codes
            code_key = ("groups", register(raw, "iu", "`codes` must hold one integer"), codes.G)
            if index is not None and code_key not in domains and kept(code_key[1]).min(initial=1) < 1:
                raise ValueError("The retained rows include observations without a group.")
            extent = codes.G
            if codes not in grouped:
                grouped.add(codes)
                orders += codes._orders
        else:
            code_key = ("raw", register(codes, "iu", f"`blocks[{k}]`: `codes` must hold one integer"))
            raw = kept(code_key[1])
            if code_key not in domains and raw.dtype.kind == "i" and raw.size and (lo := raw.min()) < 0:
                raise ValueError(f"`blocks[{k}]`: `codes` must be nonnegative, not {lo}.")
        domains.setdefault(code_key, set()).update(levels)
        if extent is not None and extents.setdefault(code_key, extent) != extent:
            raise ValueError("Different encodings of one partition must have the same number of levels.")
        return code_key

    def factor(spec, k):
        if (not isinstance(spec, Mapping) or len(spec) != 2 or spec.get("codes") is None or
                not set(spec) <= {"codes", "encoding", "positions", "map"}):
            raise ValueError(f"`blocks[{k}]`: each factor needs `codes` and one of `positions`, `map` or `encoding`.")
        table = None
        if "encoding" in spec:
            table = floats(spec["encoding"], f"`blocks[{k}]`: `encoding`")
            if table.ndim != 2 or not all(table.shape):
                raise ValueError(f"`blocks[{k}]`: `encoding` must be a nonempty table.")
            width = table.shape[1]
        elif "map" in spec:
            m = spec["map"]
            table = array(m)
            if (table.ndim != 1 or not table.size or table.dtype.kind not in "iu" or np.ma.is_masked(m)
                    or int(table.min()) < -1 or not 0 <= int(table.max()) < np.iinfo(np.int32).max):
                raise ValueError(f"`blocks[{k}]`: `map` must contain column indices or -1, with at least one column.")
            width = int(table.max()) + 1
        else:
            levels = tuple(map(integer, spec["positions"]))
            if not levels or any(i >= j for i, j in zip((-1, *levels), levels)):
                raise ValueError(f"`blocks[{k}]`: factor `positions` must be increasing nonnegative level indices.")
            return membership(spec["codes"], levels, None, k), levels, None
        return membership(spec["codes"], (), len(table), k), range(width), table

    for k, block in enumerate(blocks):
        unknown = [key for key in block if key not in ("names", "values", "codes", "positions", "encoding", "factors")]
        if unknown or "names" not in block:
            raise TypeError(f"`blocks[{k}]` has {f'an unknown entry, {unknown[0]!r}' if unknown else 'no `names`'}: the "
                            "entries of a block are `names`, `values`, `codes`, `positions`, `encoding` and `factors`.")
        labels = block["names"]
        if isinstance(labels, str) or not all(isinstance(s, str) for s in labels):
            raise TypeError(f"`blocks[{k}]`: `names` must be a list of strings, not {labels!r}.")
        if not len(labels) and "factors" not in block:
            if tuple(block.get("positions", ())):
                raise ValueError(f"`blocks[{k}]`: `positions` must be empty without column names.")
            continue
        values = [register(v, "biuf", f"`blocks[{k}]`: `values` must be a list of vectors, each with one real number")
                  for v in block.get("values", ())]
        width = len(values) or 1
        if "factors" in block or "encoding" in block:
            if "factors" in block:
                if any(name in block for name in ("codes", "positions", "encoding")) or block["factors"] is None:
                    raise ValueError(f"`blocks[{k}]`: `factors` replaces `codes`, `positions` and `encoding`.")
                axes = [factor(spec, k) for spec in block["factors"]]
                if not axes:
                    raise ValueError(f"`blocks[{k}]`: `factors` cannot be empty.")
            else:
                if "positions" in block or block.get("codes") is None:
                    raise ValueError(f"`blocks[{k}]`: `encoding` requires `codes` and replaces `positions`.")
                axes = [factor(dict(codes=block["codes"], encoding=block["encoding"]), k)]
            for _, levels, _ in axes:
                width *= len(levels)
            if width != len(labels):
                raise ValueError(f"`blocks[{k}]`: the factor encoding must match the output width.")
            requests.append((labels, values, axes))
            continue

        # Legacy positions select flattened numeric/level pairs. Normalize
        # partial rectangles before assembling the same ordered terms.
        positions = tuple(map(integer, block.get("positions", range(len(labels)))))
        if len(positions) != len(labels) or any(i >= j for i, j in zip((-1, *positions), positions)):
            raise ValueError(f"`blocks[{k}]`: `positions` must hold one increasing nonnegative position for each of the "
                             f"{len(labels)} names, not {positions}.")
        codes = block.get("codes")
        key = None
        if codes is not None:
            key = membership(codes, (p // width for p in positions), None, k)
        elif positions[-1] >= width:
            raise ValueError(f"`blocks[{k}]`: without `codes`, a block has the columns of `values` or "
                             f"one column of ones: its positions are below {width}, not {positions}.")
        start = 0
        for levels, indices in _runs(positions, width):
            end = start + len(levels) * len(indices)
            axes = [(key, levels, None)] if key is not None else []
            requests.append((labels[start:end], [values[i] for i in indices] if values else [], axes))
            start = end

    if indexed:
        orders += tuple(indexed.values())
        _check_orders(orders, n)
    partitions = {}
    for key, levels in domains.items():
        codes, domain, remap = _partition(kept(key[1]), levels, extents.get(key), key[0] == "groups")
        partitions[key] = (_immutable(codes), domain, remap)

    for labels, values, axes in requests:
        parts = []
        if values:
            key = ("n", tuple(values))
            component = builder.get(key)
            if component is None:
                component = builder.numeric(key, [kept(k) for k in values], owned=index is not None)
            parts.append(component)
        # A term must have distinct variable slots even when one
        # partition plays two roles. Share each role across terms.
        roles = {}
        for code_key, levels, table in axes:
            codes, domain, remap = partitions[code_key]
            role = roles.get(code_key, 0)
            roles[code_key] = role + 1
            key = ("f", code_key, role)
            variant = levels if table is None else ("table", _view(table))
            component = builder.get(key, variant=variant)
            if component is None:
                cmap = contrast = None
                if table is None:
                    cmap = np.full(domain, -1, dtype=np.int32)
                    pos = list(levels) if remap is None else [remap[l] for l in levels]
                    cmap[pos] = np.arange(len(pos), dtype=np.int32)
                elif table.ndim == 1:
                    cmap = table
                else:
                    contrast = table
                component = builder.factor(key, codes, [""] * len(levels), variant=variant,
                                           contrast=contrast, cmap=cmap)
            parts.append(component)
        builder.add(list(labels), parts)
    result = Design(structure=builder.finish(index=None))
    if orders:
        result._inherit_orders(orders, index)
    if index is not None and result._row_selection is None:
        result._row_selection = _immutable(index)
    if result.index is None:
        # A grouping may have been made on an earlier gather. Keep
        # positions in that original design, without inventing labels.
        if result._row_selection is None:
            del result.index  # implicit 0..n-1 until the display index is requested
        else:
            result.index = result._structure.index = result._positions = _immutable(result._row_selection)
    return result


def _column(a):
    if _byte_backed(a):
        return np.ndarray((a.size, 1), dtype=a.dtype, buffer=a.base, order="F")
    return a[:, None]


def _numeric(a, names, *, owned=False):
    """Keep an aligned float64 block, sharing payloads but not array metadata."""
    if a.dtype != np.float64:
        a, owned = floats(a), True
    if owned or _byte_backed(a) or not (a.flags.f_contiguous and a.flags.aligned):
        a, owned = _immutable(a), True
    else:
        a = a.view()
    return Component("n", 0, "", names, values=a, borrowed=not owned, dtypes=[a.dtype] * len(names))


def _parts(d, scale, columns):
    """Keep only contributing terms. Return their local column selection in caller order."""
    if d._structure is None:
        terms = [Term(0, d.columns, [_numeric(d._dense, d.columns, owned=not d._shared)])] if d.p else []
    else:
        terms = d._structure.terms
    if columns is None:
        if scale is None:
            return terms, None
        positions = [None] * len(terms)
    else:
        # Narrow before freezing or resolving any mixed scaled term.
        # The inverse restores repeats and order after rebasing the slots.
        unique, inverse = np.unique(columns, return_inverse=True)
        ends = np.searchsorted(unique, [0] + [t.off + t.count for t in terms])
        active, positions = [], []
        for t, lo, hi in zip(terms, ends, ends[1:]):
            if lo != hi:
                active.append(t)
                positions.append(unique[lo:hi] - t.off)
        terms = active

    # Formulaic multiplies multi-column and scalar components separately.
    # A first scalar can follow a multi-column product, but a second
    # would be multiplied into the first before reaching its entries.
    count = len(_scales(scale))

    def needs_entries(t):
        wide = sum(len(c.names) > 1 for c in t.components)
        return (len(t.components) + count >= 32 or  # SMAXC in the core
                (wide > 0 and (wide != len(t.components) or count > 1)))

    resolve = [bool(count) and needs_entries(t) for t in terms]
    if any(resolve) and d._structure is not None:
        # All retained terms of this operand must observe the same
        # input values, including main effects of a saved interaction.
        from ._storage import freeze_design

        if len(terms) != len(d._structure.terms):
            kept, names = [], []
            for t in terms:
                kept.append(replace(t, off=len(names)))
                names.extend(t.names)
            d = Design(structure=replace(d._structure, terms=kept, names=names, spec=None))
            d._scale = scale
        d = freeze_design(d)
        terms, scale = d._structure.terms, d._scale
    multipliers = []
    if not all(resolve):
        for v in _scales(scale):
            values = _column(v) if len(v) == d.n else np.broadcast_to(v, (d.n, 1))
            multipliers.append(_numeric(values, [""]))
    parts, offsets, width = [], [], 0
    for t, dense, keep in zip(terms, resolve, positions):
        if dense:
            matrix = d
            if d._structure is not None:
                block = replace(d._structure, terms=[replace(t, off=0)], names=t.names, spec=None)
                matrix = Design(structure=block)
                matrix._scale = scale
            if keep is not None and len(keep) != t.count:
                matrix = matrix[:, keep]
                keep = np.arange(len(keep))
            t = Term(0, matrix.columns, [_numeric(matrix.to_numpy(), matrix.columns, owned=True)])
        elif multipliers:
            t = Term(t.off, t.names, [*t.components, *multipliers])
        if keep is not None:
            offsets.append(width + keep)
        parts.append(t)
        width += t.count
    if offsets:
        columns = np.concatenate(offsets)[inverse]
    return parts, columns


def _column_stack(xs):
    """Bind existing blocks to one position space without expanding their columns."""
    from ._algebra import DesignColumns, _subset
    from ._groups import _check_orders, _row_orders

    design = next((x for x in xs if isinstance(x, _LocalMatrix)), None)
    if design is None:
        return np.column_stack(xs)
    n = design.n
    orders = tuple(o for x in xs for o in _row_orders(x))
    _check_orders(orders, n)
    parents = [x._parent if isinstance(x, DesignColumns) else x for x in xs]
    selected = [] if any(x is not d for x, d in zip(xs, parents)) else None
    # An outer scale common to every supplied block can stay outside.
    common = getattr(parents[0], "_scale", None)
    if common is not None:
        views = tuple(map(_view, _scales(common)))
        if not all(isinstance(d, Design) and tuple(map(_view, _scales(d._scale))) == views for d in parents):
            common = None

    names, terms = [], []
    for x, parent in zip(xs, parents):
        if isinstance(parent, Design):
            width = parent.p
            if parent.n != n:
                raise ValueError("Every block must have the same number of rows.")
            columns = x._cols if x is not parent else None
            parts, columns = _parts(parent, None if common is not None else parent._scale, columns)
        else:
            # A sum of designs has no product decomposition. Resolve only
            # that operand, leaving every other input in its own layout.
            a = floats(x, "column_stack()")
            if a.ndim == 1:
                a = _column(a)
            if a.ndim != 2 or a.shape[0] != n:
                raise ValueError("Every block must have the same number of rows.")
            width, columns = a.shape[1], None
            labels = getattr(x, "columns", None)
            if labels is None and width == 1 and getattr(x, "name", None) is not None:
                labels = [x.name]
            if labels is None:
                labels = [f"x{j}" for j in range(len(names), len(names) + width)]
            labels = list(map(str, labels))
            c = _numeric(a, labels, owned=isinstance(x, (_LocalMatrix, list, tuple)) or np.ma.isMaskedArray(x))
            parts = [Term(0, labels, [c])] if width else []
        if selected is not None:
            selected.append(len(names) + (np.arange(width) if columns is None else columns))
        for t in parts:
            terms.append(Term(len(names), list(t.names), t.components))
            names.extend(t.names)

    # Slot numbers are local to each input. Rebase by live buffer view
    # and code domain, never by equal values, equal labels, or slot number.
    bindings, components = {}, {}

    def bind(c, roles):
        factor = c.kind == "f"
        a = c.codes if factor else c.values
        key = (c.kind, _view(a), c.nrc if factor else None, c.borrowed)
        role = roles.get(key, 0)
        if factor:
            roles[key] = role + 1
        token = (id(c), role)
        if token not in components:
            v, held = bindings.setdefault((key, role), (len(bindings), a))
            components[token] = replace(c, var=v, **({"codes": held} if factor else {"values": held}))
        return components[token]

    bound = []
    for t in terms:
        roles = {}
        bound.append(replace(t, components=[bind(c, roles) for c in t.components]))
    sources = {id(b.array): b for d in parents if isinstance(d, Design) and d._structure is not None
               for b in d._structure.buffers.values()}
    shared = {v: sources[id(a)] for v, a in bindings.values() if id(a) in sources}
    out = Design(structure=Structure(bound, names, n, len(bindings), spec=None, index=None, buffers=shared))
    out._inherit_orders(orders)
    out._scale = common
    return out if selected is None else _subset(out, np.concatenate(selected))
