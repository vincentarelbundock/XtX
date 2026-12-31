"""Preview ready SQL without I/O, or observe a normal graph execution."""

from contextvars import ContextVar
import operator
import re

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


def tiled():
    report = _analysis.get()
    if report is not None and "tiled row expressions" not in report["optimizations"]:
        report["optimizations"].append("tiled row expressions")


def _ready(scope, number):
    """Only intrinsic, independent reductions. Never run arbitrary graph callbacks."""
    from ._remote import RemoteDesign, RemoteTransposed
    from ._remote_columns import RemoteColumn, RemoteColumnT

    node = scope.nodes[number]
    if not scope.records[number][1] or scope.refs((node.args, node.kw)) or not node.args:
        return False
    x = node.args[0]
    if node.name == "matmul" and type(x) in (RemoteTransposed, RemoteColumnT):
        if node.fun is not operator.matmul or len(node.args) != 2:
            return False
        # In particular, never consume a one-shot iterator of responses.
        if not isinstance(node.args[1], (RemoteDesign, RemoteColumn, str, list, tuple)):
            return False
        d = x.design._base if type(x) is RemoteTransposed else x.T._design
    elif type(x) is RemoteDesign and node.name in ("crossprod", "sum", "mean"):
        d = x
    elif type(x) is RemoteColumn and node.name in ("sum", "mean", "min", "max"):
        d = x._design
    else:
        return False
    if node.name != "matmul" and node.fun is not getattr(type(x), node.name).__wrapped__:
        return False
    return not d._pending_levels


def _preview(scope, operations, report, steps):
    from ._graph import _missing
    from ._remote import RemoteDesign

    def get(i):
        return scope.builder.values[-1 - i] if i < 0 else scope.nodes[i].value

    ready = set()
    for step, ids in steps:
        if step == "rows":
            if not ids.designs or type(get(ids.designs[0])) is not RemoteDesign:
                continue
            if any(get(i) is _missing for i in (*ids.designs, *ids.inputs)):
                continue
            outputs = ids.outputs
        elif step == "call":
            outputs = ids
        else:
            continue
        try:
            if step == "rows":
                scope.planner.rows(ids, get)
            else:
                i = ids[0]
                node = scope.nodes[i]
                if operations[i][2] == 1 and node.value is _missing and _ready(scope, i):
                    node.fun(*node.args, **node.kw)
        except Captured as capture:
            d = capture.design
            report["statements"].extend(_statement(d._con, d._source, sql) for sql in capture.sql)
            ready.update(outputs)
        except Pending:
            pass
    report["pending"] = [i for i, _, stage in operations
                         if stage >= 0 and i not in ready and scope.nodes[i].value is _missing]


def explain(scope, value, operations, analyze, steps):
    from ._graph import _active
    from ._plan import _constant_varying

    report = {"operations": operations, "statements": [], "optimizations": [], "pending": []}
    if scope.compress:
        report["optimizations"].append("block compression")
        if not analyze:
            report["pending"] = [i for i, _, stage in operations if stage >= 0]
            return report
    if not analyze and any(step == "rows" for step, _ in steps):
        report["optimizations"].append("tiled row expressions")
    if any(scope.nodes[i].fun is _constant_varying for i, _, stage in operations if stage >= 0):
        report["optimizations"].append("within-group constancy")
    if any(name == "standardize" and stage >= 0 for _, name, stage in operations):
        report["optimizations"].append("grouped standardization")
    if any(name == "within_gram" and stage >= 0 for _, name, stage in operations):
        report["optimizations"].append("within-group Gram")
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
            _preview(scope, operations, report, steps)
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
