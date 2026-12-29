"""Preview ready SQL without I/O, or observe a normal graph execution."""

from contextvars import ContextVar
import operator
import re

from . import _core

previewing = ContextVar("xtx_preview", default=False)
_analysis = ContextVar("xtx_analysis", default=None)


class Pending(Exception):
    """A planning decision needs a database result."""


class Captured(Pending):
    def __init__(self, design, sql):
        self.design, self.sql = design, sql


def _statement(con, source, sql, frame=None):
    from ._remote_dialects import DialectConnection

    return {
        "sql": con.translate(sql) if isinstance(con, DialectConnection) else sql,
        "source_references": sql.count(source) if source else None,
        "ctes": len(re.findall(r"\bAS\s+(?:MATERIALIZED\s+)?\(\s*(?:SELECT|WITH)\b", sql, re.I)),
        "host_rows": None if frame is None else len(frame),
        "host_bytes": None if frame is None else int(frame.memory_usage(index=True, deep=True).sum()),
    }


def observe(con, source, sql, frame=None):
    report = _analysis.get()
    if report is not None:
        report["statements"].append(_statement(con, source, sql, frame))


def fused():
    report = _analysis.get()
    if report is not None and "query fusion" not in report["optimizations"]:
        report["optimizations"].append("query fusion")


def tiled():
    report = _analysis.get()
    if report is not None and "tiled row expressions" not in report["optimizations"]:
        report["optimizations"].append("tiled row expressions")


def _ready(node):
    """Only intrinsic, independent reductions. Never run arbitrary graph callbacks."""
    from ._remote import RemoteDesign, RemoteTransposed
    from ._remote_columns import RemoteColumn, RemoteColumnT

    if not node.scan or node.deps or not node.args:
        return False
    x = node.args[0]
    if node.name == "matmul" and type(x) in (RemoteTransposed, RemoteColumnT):
        if node.fun is not operator.matmul or len(node.args) != 2:
            return False
        # In particular, never consume a one-shot iterator of responses.
        if not isinstance(node.args[1], (RemoteDesign, RemoteColumn, str, list, tuple)):
            return False
        d = x.design if type(x) is RemoteTransposed else x.T._design
    elif type(x) is RemoteDesign and node.name in ("crossprod", "sum", "mean"):
        d = x
    elif type(x) is RemoteColumn and node.name in ("sum", "mean", "min", "max"):
        d = x._design
    else:
        return False
    if node.name != "matmul" and node.fun is not getattr(type(x), node.name).__wrapped__:
        return False
    return not d._pending_levels


def _preview(scope, operations, report):
    from . import _fuse
    from ._graph import _missing

    cells = []
    for node, (_, _, stage) in zip(scope.nodes, operations):
        if stage < 0 or node.value is not _missing:
            continue
        if stage == 1 and _ready(node):
            try:
                node.fun(*node.args, **node.kw)
            except Captured as capture:
                for sql in capture.sql:
                    cells.append(_fuse._Cell(design=capture.design, sql=sql))
                continue
            except Pending:
                pass
        report["pending"].append(node.index)

    def emit(d, sql):
        report["statements"].append(_statement(d._con, d._source, sql))

    for c in cells:
        if not _core.sql_fusible(c.sql):
            emit(c.design, c.sql)
            c.done = True

    def flush(group):
        for sql, owners in _fuse._shared(group):
            emit(owners[0][0].design, sql)
            for c, _ in owners:
                c.done = True
            if len(owners) > 1 and "query fusion" not in report["optimizations"]:
                report["optimizations"].append("query fusion")
        for c in group:
            if not c.done:
                emit(c.design, c.sql)

    pending = [c for c in cells if not c.done]
    for start in range(0, len(pending), _fuse._DEPTH):
        for group in _fuse._by_connection(pending[start:start + _fuse._DEPTH]):
            flush(group)


def explain(scope, value, operations, analyze):
    from ._graph import _active, _constant_varying

    report = {"operations": operations, "statements": [], "optimizations": [], "pending": []}
    if scope.compress:
        report["optimizations"].append("block compression")
        if not analyze:
            report["pending"] = [i for i, _, stage in operations if stage >= 0]
            return report
    if not analyze:
        from ._tile_plan import fuse_tiles

        if fuse_tiles(scope.nodes, [stage for _, _, stage in operations], set(scope.refs(value)), preview=True):
            report["optimizations"].append("tiled row expressions")
    if any(scope.nodes[i].fun is _constant_varying for i, _, stage in operations if stage >= 0):
        report["optimizations"].append("within-group constancy")
    if any(name in ("standardize", "grouped_scale") and stage >= 0 for _, name, stage in operations):
        report["optimizations"].append("grouped standardization")
    if any(name == "within_gram" and stage >= 0 for _, name, stage in operations):
        report["optimizations"].append("within-group Gram")
    if any(name == "sparse_product" and stage >= 0 for _, name, stage in operations):
        report["optimizations"].append("sparse grouped product")
    if any(name == "cell_gram" and stage >= 0 for _, name, stage in operations):
        report["optimizations"].append("compressed Gram")
    if analyze:
        token = _analysis.set(report)
        try:
            scope.compute(value)
        finally:
            _analysis.reset(token)
    else:
        token = previewing.set(True)
        graph = _active.set(None)
        try:
            _preview(scope, operations, report)
        finally:
            _active.reset(graph)
            previewing.reset(token)
    statements = report["statements"]
    if any(s["ctes"] for s in statements):
        report["optimizations"].append("common table expressions")
    if any(re.search(r"\b(?:COVAR_POP|VAR_POP)\(", s["sql"]) for s in statements):
        report["optimizations"].append("grouped covariance")
    if any("WINDOW grp" in s["sql"] for s in statements):
        report["optimizations"].append("partitioned group means")
    if any(" EXCLUDE " in s["sql"] for s in statements):
        report["optimizations"].append("column pruning")
    return report
