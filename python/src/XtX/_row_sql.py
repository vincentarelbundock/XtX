"""Bind a row program to columns of one DuckDB source."""

import numpy as np

from . import _core
from ._plan import _row_operand, unpack
from ._remote import RemoteDesign, _sql_double
from ._remote_columns import RemoteColumn, _render_nodes, design_columns
from ._remote_source import _connection


def validate(designs):
    if not designs or not all(isinstance(d, RemoteDesign) and d._duckdb for d in designs):
        raise TypeError("Prepared remote designs require DuckDB.")
    base = designs[0]
    if any(_connection(d._con) is not _connection(base._con) or
           d._source != base._source or d._types != base._types for d in designs[1:]):
        raise ValueError("Prepared designs and columns must share the same DuckDB connection and source.")


def column_sql(base, x):
    """Use only catalog names. RemoteDesign.column otherwise accepts SQL text."""
    name = x
    if isinstance(x, RemoteColumn):
        if x._design is not base:
            validate((base, x._design))
            base = x._design
        name = x._label[0] if x._label and len(x._label) == 1 else None
    if not isinstance(name, str) or name not in base._types:
        raise ValueError("Supply a numeric column name or a simple column of the remote design.")
    col = base.column(name)
    if isinstance(x, RemoteColumn) and (x._nodes or x._sql != col._sql):
        raise ValueError("Prepared inputs require a simple remote column.")
    return col


def _source(designs):
    filters = tuple(dict.fromkeys(d._filter for d in designs))
    return _core.sql_text("row_source", designs[0]._source, filters)


def group_key(base, by):
    if not isinstance(by, str) or by not in base._types:
        raise ValueError("Supply an existing DuckDB column name for by.")
    sql, convert = base._group_key(by)
    # DuckDB's pandas conversion rounds large decimals and HUGEINT keys.
    return (sql if convert is None else _core.sql_text("fn", "text", [sql])), convert


def execute(ops, designs, columns, records, groups, finish, sources):
    base = designs[0]
    live, needed = _core.row_dependencies(len(designs), len(columns), ops, records)
    inputs = []
    for x, active in zip(columns, needed):
        if not active:
            inputs.append(())
        elif isinstance(x, RemoteColumn):
            inputs.append(tuple(x._sql))
        else:
            inputs.append(tuple(map(_sql_double, np.atleast_1d(_row_operand(x)))))
    # A width can require a query for factor levels. Keep dormant slots
    # empty but include all source filters in the row alignment check.
    widths = tuple(d.p if active else 0 for d, active in zip(designs, live))
    if any(active and not p for p, active in zip(widths, live)):
        raise ValueError("Expected nonempty designs.")
    matrices = tuple(design_columns(d) if active else None for d, active in zip(designs, live))
    fields = tuple(tuple(m._sql) if m is not None else () for m in matrices)
    nodes = tuple(n for m in matrices if m is not None for n in m._nodes)
    source = _render_nodes(_source(sources or designs), nodes)
    pairs = None if finish is None else np.ascontiguousarray(finish.results[:, 1:3])
    args = (groups[0], pairs) if groups else ()
    sql = _core.rows_sql(source, fields, tuple(inputs), ops, records, *args)
    try:
        frame = base._query(sql)
    except Exception as exc:
        if "Prepared designs must have the same rows" in str(exc):
            raise ValueError("Prepared designs must have the same rows.") from exc
        raise

    levels = None
    if groups and finish is None:
        levels = frame.iloc[:, 0]
        if levels.isna().any():
            raise ValueError("Missing group key.")
        frame = frame.iloc[:, 1:]
        if groups[1] is not None:
            levels = np.array([groups[1](x) for x in levels], dtype=object)
            order = levels.argsort()
            levels, frame = levels[order], frame.iloc[order]
        levels = np.asarray(levels)
    rows = frame.to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.isfinite(rows).all():
        return None
    if finish is not None:
        widths = tuple(widths[left] if left >= 0 else 1 for left in records[:, 1])
        records = finish.results
    return unpack(records, widths, levels, rows)
