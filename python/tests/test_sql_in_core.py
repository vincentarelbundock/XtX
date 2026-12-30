"""SQL text belongs in the C core, once for R and Python: a new text is a line of the tables in c/src/sqltext.c.

This counts the strings that look like SQL in the Python code, except those of messages and documentation;
test_sql_in_core.R counts those of R. Most read the columns of a table in the catalog of a database."""

import ast
import re
from pathlib import Path

import XtX

SQL = re.compile(r"\b(SELECT|FROM|WHERE|BY|CASE|WHEN|CAST|SUM|COUNT|MIN|MAX|COALESCE|NULLIF|JOIN|OVER|AS|AND|OR|NOT|NULL"
                 r"|CREATE|DROP|LIMIT)\b|\b(isnan|isinf|isfinite|abs|exp|ln|sqrt|floor|pow|greatest|least|lambda) *\(")


def strings(node):
    if isinstance(node, ast.Raise) or (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
        return
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield node.value
    for child in ast.iter_child_nodes(node):
        yield from strings(child)


def test_no_new_sql():
    files = sorted(Path(XtX.__file__).parent.glob("*.py"))
    found = [f"{f.name}: {s}" for f in files for s in strings(ast.parse(f.read_text(encoding="utf-8"))) if SQL.search(s)]
    assert len(found) == 23, "\n".join(
        ["More SQL in Python: write it in c/src/sqltext.c. Less: lower the number in this test.", *found])
