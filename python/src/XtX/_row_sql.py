"""Bind a row program to columns of one DuckDB source."""

import numpy as np

from . import _core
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


def execute(program, designs, columns, selected):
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
    sql = _core.rows_sql(source, tuple(tuple(m._sql) for m in matrices), tuple(inputs), program.ops, records)
    try:
        row = base._query(sql).to_numpy(dtype=np.float64)[0]
    except Exception as exc:
        if "Prepared designs must have the same rows" in str(exc):
            raise ValueError("Prepared designs must have the same rows.") from exc
        raise
    if not np.isfinite(row).all():
        return None

    out = []
    start = 0
    for _, left, right, *_ in records:
        if left < 0:
            out.append(float(row[start]))
            start += 1
        else:
            shape = (designs[left].p,) if right < 0 else (designs[left].p, designs[right].p)
            stop = start + int(np.prod(shape))
            out.append(row[start:stop].reshape(shape, order="F"))
            start = stop
    return tuple(out)
