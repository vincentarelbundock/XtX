"""Bind a row program to columns of one DuckDB source."""

import os

import numpy as np

from . import _core
from ._plan import TYPE, grouped_result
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
        validate((base, x._design))
        name = x._label[0] if x._label and len(x._label) == 1 else None
    if not isinstance(name, str) or name not in base._types:
        raise ValueError("Supply a numeric column name or a simple column of the remote design.")
    col = base.column(name)
    if isinstance(x, RemoteColumn) and (x._nodes or x._sql != col._sql):
        raise ValueError("Prepared inputs require a simple remote column.")
    return col._sql[0]


def describe(x):
    """Zero denotes the shared, unknown observation count. Never query levels here."""
    if os.environ.get("XTX_SQL_ROWS") != "1":
        return None
    if type(x) is RemoteDesign and x._duckdb and not x._pending_levels:
        # Prediction for an uncached ENUM would fetch a dictionary during translation.
        if any(v.kind == "factor" and x._types[v.col].startswith("ENUM")
               and v.col not in vars(x).get("_enum_dicts", {}) for v in x._vars):
            return None
        return (TYPE["design"], 2, 0, x.p, 0, 0) if x.p else None
    if type(x) is RemoteColumn and x._design._duckdb:
        try:
            column_sql(x._design, x)
        except (TypeError, ValueError):
            return None
        return TYPE["double"], 1 if x._vec else 2, 0, 1, 0, 0
    return None


def block(program, designs, get):
    """Only decline before submitting SQL. Execution errors belong to the caller."""
    columns = []
    try:
        validate(designs)
        base = designs[0]
        # Ordinary remote arithmetic requires identity, even for the same table.
        if any(d is not base for d in designs):
            return None
        for ref in program.inputs:
            x = get(ref)
            if isinstance(x, RemoteColumn):
                if x._design is not base:
                    return None
            else:
                # Only coefficients and scalar literals are local to a remote program.
                x = np.asarray(x, dtype=np.float64).reshape(-1)
                if not x.size or not np.isfinite(x).all():
                    return None
            columns.append(x)
        sql, records = _translate(program, designs, columns, range(len(program.results)), None, None)
    except (TypeError, ValueError, NotImplementedError):
        return None
    out = _query(designs, sql, records, None, None)
    if out is None:
        raise ValueError("Non-finite value in DuckDB row reduction.")
    return out


def _source(designs):
    # Different predictors can induce different missing-value filters. Check
    # membership on the unfiltered source in the reduction query itself.
    first, *others = dict.fromkeys(d._filter for d in designs)
    where = f"({first}) IS TRUE"
    if others:
        different = " OR ".join(f"(({f}) IS TRUE) <> ({where})" for f in others)
        where = (f"CASE WHEN {different} THEN error('Prepared designs must have the same rows') "
                 f"ELSE {where} END")
    return f"SELECT s.* FROM ({designs[0]._source}) AS s WHERE {where}"


def group_key(base, by):
    if not isinstance(by, str) or by not in base._types:
        raise ValueError("Supply an existing DuckDB column name for by.")
    sql, convert = base._group_key(by)
    # DuckDB's pandas conversion rounds large decimals and HUGEINT keys.
    return (sql if convert is None else f"CAST(({sql}) AS VARCHAR)"), convert


def execute(program, designs, columns, selected, key=None, pairs=None):
    sql, records = _translate(program, designs, columns, selected, key, pairs)
    return _query(designs, sql, records, key, pairs)


def _translate(program, designs, columns, selected, key, pairs):
    base = designs[0]
    inputs = []
    for x in columns:
        if isinstance(x, (str, RemoteColumn)):
            inputs.append((column_sql(base, x),))
        else:
            inputs.append(tuple(map(_sql_double, np.atleast_1d(x))))
    owners = tuple(x._design for x in columns if isinstance(x, RemoteColumn))
    matrices = tuple(map(design_columns, designs))
    source = _render_nodes(_source(designs + owners), tuple(n for m in matrices for n in m._nodes))
    records = np.ascontiguousarray(program.results[list(selected)])
    groups = () if key is None else (key[0], pairs)
    sql = _core.rows_sql(source, tuple(tuple(m._sql) for m in matrices), tuple(inputs), program.ops, records, *groups)
    return sql, records


def _query(designs, sql, records, key, pairs):
    base = designs[0]
    try:
        frame = base._query(sql)
    except Exception as exc:
        if "Prepared designs must have the same rows" in str(exc):
            raise ValueError("Prepared designs must have the same rows.") from exc
        raise

    grouped = key is not None and pairs is None
    out = []
    if grouped:
        levels = frame.iloc[:, 0]
        if levels.isna().any():
            raise ValueError("Missing group key.")
        frame = frame.iloc[:, 1:]
        if key[1] is not None:
            levels = np.array([key[1](x) for x in levels], dtype=object)
            order = levels.argsort()
            levels, frame = levels[order], frame.iloc[order]
        out.append(np.asarray(levels))
    rows = frame.to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.isfinite(rows).all():
        return None

    widths = tuple(d.p for d in designs)
    start = 0
    if pairs is not None:
        sizes = [widths[left] if left >= 0 else 1 for left in records[:, 1]]
        for left, right in pairs:
            p, q = sizes[left], sizes[right]
            stop = start + p * q
            out.append(rows[:, start:stop].reshape(p, q, order="F"))
            start = stop
        return tuple(out)
    for record in records:
        left, right = record[1:3]
        p = widths[left] if left >= 0 else 1
        q = widths[right] if right >= 0 else 1
        stop = start + p * q
        values = grouped_result(rows[:, start:stop], record, widths)
        out.append(values if grouped else values[0])
        start = stop
    return tuple(out)
