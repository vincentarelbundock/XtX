"""Functions of a design summed over batches of its rows (R: r/R/reduce.R, arrow.R and design_compress.R)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import replace
from typing import Any

import numpy as np

from . import _core, _options
from ._design import Design, _data_column, _in_memory, _vector
from ._numpy import unwrap
from ._optional import F, pd

_BATCH_ROWS = 250_000  # of an Arrow source or a database


def design_reduce(x: Any, FUN: Callable | None = None, *args: Any, compress: Any = False,
                  merge: Callable | None = None, **kwargs: Any) -> Any:
    """Call a function on batches of a design, and add the results.

    The rows of a remote design, or of a design described by batches (see :func:`from_batches`), are read a batch
    at a time, so that they never need to be in memory together. On a design in memory, the function is called once:
    the same code then serves both.

    Parameters
    ----------
    x
        A design (in memory, remote or described by batches) or a numeric matrix.
    FUN
        A function of a design in memory and of the values of `args` and `kwargs` on the same rows. It returns an
        array, a number, or a dictionary of these, with the same shapes for every batch.
    *args, **kwargs
        The other inputs of `FUN`. In memory, arrays with one value (or one row) per row of `x`. For batches, names
        of columns of the data. For a remote design, names of columns, SQL expressions or columns of the design; a
        list gives a matrix. None is passed on.
    compress
        True to also group the rows that have the same values of all the variables of the design, and to sum the
        inputs, given by keyword, within the groups. Or a dictionary of options for that:

        * ``by``: the names of inputs that define the groups with the design (an offset for instance), instead of
          being summed;
        * ``statistics``: a function of the inputs that returns a dictionary of vectors to sum in their place;
        * ``moments``: the names, among these, of a variable and of its weights, for its weighted mean and sum of
          squared deviations in each group;
        * ``max_bytes``: the memory for the groups (by default 256 MiB). Their number is limited by the option
          ``remote_compress_max`` of :func:`options`.
    merge
        A function ``merge(total, result)`` that replaces the sum. `FUN` can then return any object. Without an
        order of the rows, as in a remote design, it must not depend on the order of the batches.

    Returns
    -------
    The sum of the results, as arrays of floats (numbers are floats), or what `merge` returns.

    With `compress`, a dictionary: ``compressed`` (whether the rows were grouped), ``reason`` (why not), ``rows``
    (their number) and ``result`` (the sum, None without `FUN`). If ``compressed``, also ``x`` (the design of the
    groups), ``counts`` (their numbers of rows), ``sums`` and ``keys`` (by name), and with ``moments`` a dictionary
    of ``mean`` and ``ss``.

    Notes
    -----
    Batches keep the rows with missing values, so that `FUN` can treat them with the other inputs. A remote design
    leaves out the rows with a missing variable, as always, and sends its rows in an unspecified order with one
    query: `FUN` must not use the same connection.

    Examples
    --------
    >>> import numpy as np, pandas as pd, XtX
    >>> from formulaic import model_matrix
    >>> d = pd.DataFrame({"x": np.arange(6.0), "y": [2.0, 1.0, 4.0, 3.0, 6.0, 5.0]})
    >>> D = model_matrix("~ x", d[:2], materializer=XtX.FormulaicMaterializer)
    >>> s = XtX.from_batches(D, lambda i: d[2 * i:2 * i + 2], n_chunks=3)
    >>> z = XtX.design_reduce(s, lambda X, y: {"xtx": X.crossprod(), "xty": X.T @ y}, "y")
    >>> np.linalg.solve(z["xtx"], z["xty"]).round(4)
    array([1.4286, 0.8286])

    Equal rows, for a regression on the groups:

    >>> z = XtX.design_reduce(np.array([[1.0], [2.0], [1.0]]), y=[1, 2, 3], compress=True)
    >>> np.asarray(z["x"]).ravel(), z["counts"], z["sums"]["y"]
    (array([1., 2.]), array([2., 1.]), array([4., 2.]))
    """
    if merge is not None and FUN is None:
        raise ValueError("`merge` needs `FUN`.")
    if compress is False:
        if FUN is None:
            raise ValueError("Give `FUN`, `compress` or both.")
        return _reduce(x, FUN, args, kwargs, merge)
    if compress is True:
        compress = {}
    if not isinstance(compress, dict) or not set(compress) <= {"by", "statistics", "moments", "max_bytes"}:
        raise ValueError("`compress` must be True, False or a dictionary of `by`, `statistics`, `moments` and "
                         "`max_bytes`.")
    if args:
        raise TypeError("With `compress`, give the inputs by keyword: `design_reduce(x, FUN, y=\"y\", compress=True)`.")
    groups = _Groups(kwargs, getattr(x, "n", None), **compress)

    def both(D: Any, **values: Any) -> Any:
        groups.add(D, values)
        return 0.0 if FUN is None else FUN(D, **values)

    result = _reduce(x, both, (), kwargs, merge)
    return groups.result(None if FUN is None else result)


def _reduce(x: Any, FUN: Callable, args: tuple, kwargs: dict, merge: Callable | None) -> Any:
    started, total = False, None
    for D, values in _batches(x, [*args, *kwargs.values()]):
        part = FUN(D, *values[:len(args)], **dict(zip(kwargs, values[len(args):])))
        if merge is None:
            part = _numbers(part)
            total = _add(total, part) if started else part
        else:
            total = merge(total, part) if started else part
        started = True
    if not started:
        raise ValueError("`x` has no rows.")
    return total


def _numbers(v: Any) -> Any:
    """The result of a batch as float arrays, floats, or a dictionary of them."""
    if isinstance(v, dict) and v:
        return {k: _numbers(a) for k, a in v.items()}
    a = np.asarray(v)
    if a.dtype.kind not in "iuf":
        raise TypeError("`FUN` must return numbers, numeric arrays or a dictionary of them (or give `merge`).")
    return float(a) if a.ndim == 0 else a.astype(np.float64)


def _add(a: Any, b: Any) -> Any:
    if isinstance(a, dict) and isinstance(b, dict) and list(a) == list(b):
        return {k: _add(a[k], b[k]) for k in a}
    if isinstance(a, dict) or isinstance(b, dict) or np.shape(a) != np.shape(b):
        raise ValueError("`FUN` must return the same names and shapes for every batch.")
    return a + b


# ----------------------------------------------------------------------
# Batches
# ----------------------------------------------------------------------


def from_batches(design: Any, data: Any, *, n_chunks: int | None = None, context: dict | None = None) -> DesignBatches:
    """The rows of a design in batches, for :func:`design_reduce`: they never need to be in memory together.

    Parameters
    ----------
    design
        A design made from a formula and a data frame, such as a few rows of the data, with the variables and every
        level of the factors (a new level in a batch is an error); or its ``model_spec``. It gives the columns, the
        levels, and the state of transformations such as ``poly()``.
    data
        A function of the number of a batch, from 0, that returns a data frame; or a pyarrow Table, RecordBatch or
        Dataset. Batches keep their rows with missing values, so that they have the rows of the other inputs: a
        missing number is ``nan``, and a missing value of a factor is an error.
    n_chunks
        When `data` is a function: the number of batches that it reads. Each pass over the data calls it with
        0, 1, ..., ``n_chunks - 1``, and must get the same rows.
    context
        Extra names for the formula's expressions, by default those of `design`.

    Examples
    --------
    >>> import numpy as np, pandas as pd, XtX
    >>> from formulaic import model_matrix
    >>> d = pd.DataFrame({"x": np.arange(6.0), "f": list("ababab")})
    >>> D = model_matrix("~ x + f", d[:2], materializer=XtX.FormulaicMaterializer)
    >>> s = XtX.from_batches(D, lambda i: d[3 * i:3 * i + 3], n_chunks=2)
    >>> XtX.design_reduce(s, lambda X: X.sum())
    array([ 6., 15.,  3.])
    """
    return DesignBatches(design, data, n_chunks, context)


class DesignBatches:
    """A design whose rows are read a batch at a time by :func:`design_reduce`, made by :func:`from_batches`."""

    def __init__(self, design: Any, data: Any, n_chunks: int | None, context: dict | None):
        design = unwrap(design)
        spec = getattr(design, "model_spec", design)
        if getattr(spec, "structure", None) is None:
            raise TypeError("`design` must be a design made from a formula, or its `model_spec`.")
        if callable(data):
            if not isinstance(n_chunks, (int, np.integer)) or n_chunks < 1:
                raise ValueError("`n_chunks`, the number of batches that the function gives, must be a positive integer.")
        elif not _is_arrow(data):
            raise TypeError("Batches come from a function, or from a pyarrow Table, RecordBatch or Dataset.")
        elif n_chunks is not None:
            raise ValueError("`n_chunks` is for a function that reads the batches.")
        if context is None and getattr(design, "_src", None) is not None:
            context = design._src[2]
        # (missing values are kept: the inputs of design_reduce() have the rows of the batch)
        self.model_spec = spec.update(na_action="ignore")
        self._data, self._n_chunks, self._context = data, n_chunks, context
        self.columns = list(spec.column_names)
        self.p = len(self.columns)
        self.shape = (None, self.p)

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        raise TypeError("A design in batches is read by design_reduce().")

    def __repr__(self) -> str:
        cols = ", ".join(self.columns[:6]) + (", ..." if self.p > 6 else "")
        return f"<XtX design in batches: {self.p} columns: {cols}>"

    def _read(self, names: list) -> Iterator[tuple[Design, list]]:
        for k in names:
            if k is not None and not isinstance(k, str):
                raise TypeError("The inputs of a design in batches are names of columns of the data.")
        for batch in self._frames([k for k in names if k is not None]):
            D = F.design(self.model_spec, batch, self._context)
            if D.n == 0:
                continue
            try:
                values = [None if k is None else _data_column(batch, k) for k in names]
            except KeyError as e:
                raise ValueError(f"The data have no column {e}.") from None
            if any(v is not None and len(v) != D.n for v in values):
                raise ValueError("The design of a batch does not have the rows of its data.")
            yield D, values

    def _frames(self, names: list[str]) -> Iterator[Any]:
        if callable(self._data):
            for i in range(self._n_chunks):
                yield self._data(i)
            return
        import pyarrow.dataset

        source = self._data
        if not isinstance(source, pyarrow.dataset.Dataset):
            source = pyarrow.dataset.dataset(source)
        needed = {str(v) for v in self.model_spec.required_variables} | set(names)
        columns = [c for c in source.schema.names if c in needed]
        for batch in source.to_batches(columns=columns, batch_size=_BATCH_ROWS):
            yield batch.to_pandas()


def _is_arrow(x: Any) -> bool:
    return any(t.__module__.split(".")[0] == "pyarrow" and t.__name__ in ("Table", "RecordBatch", "Dataset")
               for t in type(x).__mro__)


def _batches(x: Any, inputs: list) -> Iterator[tuple[Any, list]]:
    """The designs of the batches and the values of the inputs on their rows."""
    from ._remote import _RemoteRows

    x = unwrap(x)
    if isinstance(x, DesignBatches):
        yield from x._read(inputs)
    elif isinstance(x, _RemoteRows):
        yield from _remote_batches(x, inputs)
    else:
        x = _in_memory(x)
        values = [v if v is None else np.asarray(v.to_numpy() if hasattr(v, "to_numpy") else v) for v in inputs]
        if any(v is not None and (v.ndim not in (1, 2) or len(v) != x.n) for v in values):
            raise ValueError(f"The inputs must have one value or row per row of the design ({x.n}).")
        if x.n:
            yield x, values


def _remote_batches(x: Any, inputs: list) -> Iterator[tuple[Any, list]]:
    """One query for the variables of the design and the inputs: two would not have the same order of the rows."""
    from ._remote import _sql_column, _sql_fn
    from ._remote_columns import RemoteColumn, _stem
    from ._remote_scaled import RemoteScaled
    from ._remote_source import in_turn

    D = x._base if isinstance(x, RemoteScaled) else x
    lazy = [x._s] if D is not x else []
    parts: list = []  # the columns of each input, and whether it is a vector
    for v in inputs:
        if isinstance(v, RemoteColumn):
            lazy.append(v)
            parts.append(([v] if v.k == 1 else [v[:, j] for j in range(v.k)], v._vec))
        elif isinstance(v, (list, tuple)):
            lazy += [c for c in v if isinstance(c, RemoteColumn)]
            parts.append((list(v), False))
        else:
            parts.append(([] if v is None else [v], True))
    nodes = D._nodes(*lazy)
    exprs = [_sql_fn("text", _sql_column(v.col)) if v.kind == "factor" else v.sql for v in D._vars]
    nv = len(exprs)
    exprs += [D._expr(c, "input") for cols, _ in parts for c in cols]
    if D is not x:
        exprs.append(D._expr(x._s, "scale"))
    source = D._desc_for(" ".join(exprs), nodes)[0]
    exprs = exprs or ["1"]
    stem = _stem("r")  # (names of this statement alone: see _frames())
    names = [f"{stem}_{i}" for i in range(len(exprs))]
    sql = _core.sql_text("rows", source, D._filter, exprs, names)
    D._log.append(sql)
    with in_turn(D._con):
        result = D._con.execute(sql)
    for frame in _frames(result, D._con, names):
        n = len(frame)
        column = [frame[nm] for nm in names]
        arrays = {}
        for var, i in D._ids.items():
            v, a = D._vars[i - 1], column[i - 1]
            if v.kind == "factor":
                arrays[var] = np.ascontiguousarray(pd.Categorical(a, categories=v.texts).codes.astype(np.int32) + 1)
            else:
                arrays[var] = np.asfortranarray(a.to_numpy(dtype=np.float64).reshape(-1, 1))
        design = _with_arrays(D._structure, {k: arrays[k[0]] for k in _array_keys(D._structure)}, n)
        if D is not x:
            design = design * column[-1].to_numpy(dtype=np.float64)
        values, at = [], nv
        for (cols, vec), v in zip(parts, inputs):
            own = [a.to_numpy() for a in column[at:at + len(cols)]]
            at += len(cols)
            values.append(None if v is None else own[0] if vec else np.column_stack(own))
        yield design, values


def _frames(result: Any, con: Any, names: list[str]) -> Iterator[pd.DataFrame]:
    """The rows of a result of DuckDB, in data frames of about _BATCH_ROWS rows. Between two of them, another statement
    can take the place of the result on the connection: its columns do not have these names."""
    from ._remote_source import in_turn

    if hasattr(result, "fetch_df_chunk"):
        while True:
            with in_turn(con):
                frame = result.fetch_df_chunk(-(-_BATCH_ROWS // 2048))  # (in vectors of 2048 rows)
            if frame is None or list(frame.columns) != names:
                raise RuntimeError("Another statement ran on the connection while its rows were read in batches. Give "
                                   "the function, or the other thread, a connection of its own: con.cursor().")
            if not len(frame):
                return
            yield frame
    else:  # (the result of a relation)
        for batch in result.to_arrow_reader(_BATCH_ROWS):
            if batch.num_rows:
                yield batch.to_pandas()


# ----------------------------------------------------------------------
# The variables of a structured design as arrays
# ----------------------------------------------------------------------


def _array_key(c: Any) -> tuple:
    """What identifies an array of a design among its components: the variable, and the columns of a numeric one."""
    return (c.var, None if c.kind == "f" else tuple(c.names))


def _array_keys(S: Any) -> dict[tuple, Any]:
    """The arrays of a structure: the codes of its factors and the values of its numeric variables, once each."""
    return {_array_key(c): c.codes if c.kind == "f" else c.values for t in S.terms for c in t.components}


def _with_arrays(S: Any, arrays: dict[tuple, np.ndarray], n: int, same: list = ()) -> Design:
    """The design of a structure with other rows (``same``: structures whose tables of contrasts can have one more
    row, for values that are not a level)."""
    terms = []
    for i, t in enumerate(S.terms):
        comps = []
        for j, c in enumerate(t.components):
            for other in same:
                c = max(c, other.terms[i].components[j], key=lambda c: c.nrc if c.kind == "f" else 0)
            a = arrays[_array_key(c)]
            comps.append(replace(c, codes=a) if c.kind == "f" else replace(c, values=a))
        terms.append(replace(t, components=comps))
    return Design(structure=replace(S, terms=terms, n=n, index=None, data=None, kept=None))


def _stack(pieces: list[Design]) -> Design:
    """The rows of designs of the same model, one after the other."""
    if len(pieces) == 1:
        return pieces[0]
    if pieces[0]._structure is None:
        X = np.asfortranarray(np.concatenate([D._dense for D in pieces]))
        return Design(dense=X, names=pieces[0].columns, spec=pieces[0].model_spec)
    parts = [D._structure for D in pieces]
    arrays = [_array_keys(S) for S in parts]
    joined = {k: np.asfortranarray(np.concatenate([a[k] for a in arrays])) for k in arrays[0]}
    return _with_arrays(parts[0], joined, sum(D.n for D in pieces), parts[1:])


# ----------------------------------------------------------------------
# Groups of identical rows
# ----------------------------------------------------------------------


class _Groups:
    """The distinct rows of the batches, with the sums of the inputs."""

    def __init__(self, inputs: dict, n: int | None, by: Any = (), statistics: Callable | None = None, moments: Any = None,
                 max_bytes: float | None = None):
        self.by = [by] if isinstance(by, str) else list(by)
        if len(set(self.by)) < len(self.by) or not set(self.by) <= set(inputs):
            raise ValueError("`by` must name different inputs, given by keyword.")
        self.moments = None if moments is None else list(moments)
        if self.moments is not None and len(self.moments) != 2:
            raise ValueError("`moments` must be the names of a variable and of its weights.")
        self.statistics = statistics
        self.max_bytes = 256 * 2.0**20 if max_bytes is None else float(max_bytes)
        if not (np.isfinite(self.max_bytes) and self.max_bytes >= 1):
            raise ValueError("`max_bytes` must be a positive number.")
        limit = min(_options.get("remote_compress_max"), np.iinfo(np.int32).max)
        self.limit = int(limit if n is None else min(limit, max(n - 1, 0)))
        self.rows, self.groups = 0, 0
        self.reason: str | None = None
        self.table: Any = None
        self.names: list[str] = []
        self.pieces: list[Design] = []
        self.keys: list[dict] = []

    def add(self, D: Any, values: dict[str, Any]) -> None:
        self.rows += D.n
        if self.reason is not None:
            return
        if not isinstance(D, Design) or D._scale is not None:
            self.reason = "unsupported layout"
            return
        keys = {k: _vector(values[k], D.n, k) for k in self.by}
        sums = {k: v for k, v in values.items() if k not in self.by} if self.statistics is None else (
            self.statistics(**values))
        if not isinstance(sums, dict):
            raise TypeError("`statistics` must return a dictionary of vectors.")
        sums = {k: _vector(v, D.n, k) for k, v in sums.items()}
        at = None
        if self.moments is not None:
            if not set(self.moments) <= set(sums) or np.any(sums[self.moments[1]] < 0):
                raise ValueError("`moments` must name a variable and non-negative weights among the sums.")
            at = np.array([list(sums).index(k) for k in self.moments], dtype=np.int32)
        arrays = {(0, ""): np.asfortranarray(D._dense)} if D._structure is None else _array_keys(D._structure)
        ints = [a for a in arrays.values() if a.dtype.kind == "i"]
        doubles = [np.ascontiguousarray(a[:, j]) for a in arrays.values() if a.dtype.kind == "f" for j in range(a.shape[1])]
        doubles += keys.values()
        if self.table is None:
            self.names, self.layout = list(sums), (len(ints), len(doubles))
            self.table = _core.patterns_new(*self.layout, len(sums) + 2 * (at is not None), self.limit, self.max_bytes)
        elif self.names != list(sums) or self.layout != (len(ints), len(doubles)):
            raise ValueError("The columns to group or to sum changed between batches.")
        first = _core.patterns_add(self.table, D.n, ints, doubles, list(sums.values()), at)
        if first is None:
            self.reason, self.pieces, self.keys, self.table = "limit exceeded", [], [], None
        elif len(first):
            self.groups += len(first)
            self.pieces.append(D[first])
            self.keys.append({k: v[first] for k, v in keys.items()})

    def result(self, result: Any) -> dict[str, Any]:
        out = {"compressed": False, "reason": self.reason, "rows": self.rows, "result": result}
        if self.reason is None and self.groups >= self.rows:
            out["reason"] = "insufficient repetition"
        if out["reason"] is not None:
            return out
        k = len(self.names)
        totals = _core.patterns_totals(self.table, k + 2 * (self.moments is not None))
        if not np.all(np.isfinite(totals)):
            out["reason"] = "non-finite sum"
            return out
        out.update(compressed=True, x=_stack(self.pieces), counts=totals[:, 0].copy(),
                   sums={nm: totals[:, i + 1].copy() for i, nm in enumerate(self.names)},
                   keys={nm: np.concatenate([p[nm] for p in self.keys]) for nm in self.by})
        if self.moments is not None:
            out["moments"] = {"mean": totals[:, k + 1].copy(), "ss": totals[:, k + 2].copy()}
        return out
