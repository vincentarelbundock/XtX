"""Construct a design from compact blocks supplied by a formula frontend."""

from __future__ import annotations

import sys
from itertools import groupby
from operator import index as integer

import numpy as np

from ._design import Design
from ._numpy import floats
from ._structure import Builder, _immutable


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


def _factor(raw, levels):
    # Positions can be sparse (a selection from a much wider design).
    # Avoid allocating a table up to an arbitrary caller-supplied code.
    if levels[-1] > 4 * len(levels) + 256:
        # (one type: NumPy converts int64 with uint64 to float64, where codes beyond 2**53 share a value)
        table, raw = np.asarray(levels, dtype=np.uint64), raw.astype(np.uint64, copy=False)
        at = np.minimum(np.searchsorted(table, raw), len(levels) - 1)
        ids = np.where(table[at] == raw, at, len(levels)).astype(np.int32)
        ids += 1
        cmap = np.arange(len(levels) + 1, dtype=np.int32)
        cmap[-1] = -1
    else:
        stop = levels[-1] + 1
        cmap = np.full(stop + 1, -1, dtype=np.int32)
        cmap[list(levels)] = np.arange(len(levels), dtype=np.int32)
        # Collapse omitted levels beyond the last selected one. The core
        # uses one-based codes and -1 in the map for an all-zero row.
        if raw.size and raw.max() > stop:
            raw = np.minimum(raw, stop)
        ids = np.add(raw, 1, dtype=np.int32, casting="unsafe", order="C")
    return ids, cmap


def from_blocks(blocks, *, n: int | None = None, valid=None) -> Design:
    """Build a design from compact blocks without parsing a formula or expanding indicators.

    Supply the input row count ``n`` or a boolean vector ``valid`` selecting rows.
    The design's index records the retained zero-based positions. Each block is
    a mapping with ``names`` in output order and these optional entries (any other is an error):

    * ``values``: a sequence of numeric vectors, one per numeric column.
    * ``codes``: one nonnegative integer per row identifying its level.
    * ``positions``: increasing zero-based column positions to keep. By
      default these are 0 through len(names) - 1. With k numeric columns,
      position j selects numeric column j % k for level j // k, zero elsewhere.

    Masked numeric values become NaN. A masked code must be excluded
    by ``valid``, and the selection itself cannot have missing values.

    Without codes, positions select numeric columns directly. Without values,
    use a single implicit column of ones, giving indicators or an intercept.
    Unselected levels produce zeros. Reuse arrays across blocks to share
    storage. Contiguous float64 vectors can be borrowed, so do not mutate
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
    index = np.arange(n) if valid is None or valid.all() else np.flatnonzero(valid)
    builder = Builder(len(index))
    buffers = {}

    def register(vector, kinds, what):
        a = array(vector)
        if a.ndim != 1 or len(a) != n or a.dtype.kind not in kinds:
            raise ValueError(f"{what} per row ({n}), not {a.dtype} values of shape {a.shape}.")
        if np.ma.isMaskedArray(vector) and np.ma.is_masked(vector):
            if kinds == "iu":
                if len(index) == n or np.ma.getmaskarray(vector)[index].any():
                    raise ValueError("Retained rows cannot have masked `codes`.")
            else:
                # Distinct masks over the same data represent distinct inputs.
                # Resolve them before comparing the underlying views.
                a = _immutable(floats(vector, what))
        # Different array wrappers can refer to the same input. Hold a
        # reference until construction finishes so addresses cannot be reused.
        key = (a.__array_interface__["data"][0], a.dtype, a.strides)
        buffers[key] = a
        return key

    def kept(key):
        a = buffers[key]
        return a if len(index) == n else a[index]

    for k, block in enumerate(blocks):
        unknown = [key for key in block if key not in ("names", "values", "codes", "positions")]
        if unknown or "names" not in block:
            raise TypeError(f"`blocks[{k}]` has {f'an unknown entry, {unknown[0]!r}' if unknown else 'no `names`'}: the "
                            "entries of a block are `names`, `values`, `codes` and `positions`.")
        labels = block["names"]
        if isinstance(labels, str) or not all(isinstance(s, str) for s in labels):
            raise TypeError(f"`blocks[{k}]`: `names` must be a list of strings, not {labels!r}.")
        positions = tuple(map(integer, block.get("positions", range(len(labels)))))
        if len(positions) != len(labels) or any(i >= j for i, j in zip((-1, *positions), positions)):
            raise ValueError(f"`blocks[{k}]`: `positions` must hold one increasing nonnegative position for each of the "
                             f"{len(labels)} names, not {positions}.")
        if not positions:
            continue
        values = [register(v, "biuf", f"`blocks[{k}]`: `values` must be a list of vectors, each with one real number")
                  for v in block.get("values", ())]
        codes = block.get("codes")
        code_key = None if codes is None else register(codes, "iu", f"`blocks[{k}]`: `codes` must hold one integer")
        width = len(values) or 1
        if codes is None and positions[-1] >= width:
            raise ValueError(f"`blocks[{k}]`: without `codes`, a block has the columns of `values` or one column of ones: "
                             f"its positions are below {width}, not {positions}.")
        start = 0
        for levels, indices in _runs(positions, width):
            parts = []
            if values:
                key = ("n", tuple(values[i] for i in indices))
                component = builder.get(key)
                if component is None:
                    # Selecting rows by integer index already detached those buffers.
                    component = builder.numeric(key, [kept(k) for k in key[1]], owned=len(index) != n)
                parts.append(component)
            if codes is not None:
                key = ("f", code_key, levels)
                component = builder.get(key)
                if component is None:
                    raw = kept(code_key)
                    if raw.dtype.kind == "i" and raw.size and raw.min() < 0:
                        raise ValueError(f"`blocks[{k}]`: `codes` must be nonnegative, not {raw.min()}.")
                    ids, cmap = _factor(raw, levels)
                    component = builder.factor(key, ids, [""] * len(levels), cmap=cmap)
                parts.append(component)
            end = start + len(levels) * len(indices)
            builder.add(list(labels[start:end]), parts)
            start = end
    return Design(structure=builder.finish(index=index))
