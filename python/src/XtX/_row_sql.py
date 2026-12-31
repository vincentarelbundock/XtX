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


def execute(ops, designs, columns, records, groups, finish):
    base = designs[0]
    inputs = []
    owners = []
    for x in columns:
        if isinstance(x, RemoteColumn):
            inputs.append(tuple(x._sql))
            owners.append(x._design)
        else:
            inputs.append(tuple(map(_sql_double, np.atleast_1d(_row_operand(x)))))
    matrices = tuple(map(design_columns, designs))
    source = _render_nodes(_source(designs + tuple(owners)), tuple(n for m in matrices for n in m._nodes))
    pairs = None if finish is None else np.ascontiguousarray(finish.results[:, 1:3])
    args = (groups[0], pairs) if groups else ()
    sql = _core.rows_sql(source, tuple(tuple(m._sql) for m in matrices), tuple(inputs), ops, records, *args)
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
    widths = tuple(d.p for d in designs)
    if finish is not None:
        widths = tuple(widths[left] if left >= 0 else 1 for left in records[:, 1])
        records = finish.results
    return unpack(records, widths, levels, rows)
