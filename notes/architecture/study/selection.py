"""Probe source aliases, DuckDB projection and the cost of an unused input.

Run on the pinned study build. Rebinding the packet below simulates the
compiler returning a single physical slot. It is a measurement control.
"""
from contextlib import ExitStack
import os
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import duckdb
from formulaic import ModelSpec
import numpy as np
import pandas as pd
import XtX
from XtX import _core, _plan, _row_sql

XtX.options(threads=4)
assert XtX._core.__file__.startswith(os.environ["XTX_EXPECT"] + "/") and XtX.options()["threads"] == 4


def duplicate(X, w):
    return dict(a=X.T @ (w[:, None] * X), b=X.T @ (X * w[:, None]))


def selective(X, u, w):
    return dict(total=np.sum(u), H=X.T @ (w[:, None] * X))


def time_pair(*calls):
    results = [[] for call in calls]
    for call in calls:
        call()
    for i in range(16):
        for j in ([1, 0] if i % 2 else [0, 1]):
            start = perf_counter_ns()
            calls[j]()
            results[j].append((perf_counter_ns() - start) / 1e6)
    return [median(x) for x in results]


original = XtX.design_compile(duplicate, coefficients=None, rows="w")
records = original.program.results
print("Compiled", records.tolist())
assert len(records) == 2 and np.array_equal(records[0, 1:], records[1, 1:])
shared = original._replace(slots=dict(a=0, b=0), program=original.program._replace(results=records[:1]))
rng = np.random.default_rng(14)
M = rng.normal(size=(128, 20000)).T
w = rng.uniform(.1, 1.1, M.shape[0])
owned = XtX.design_own(M)
a, b = [plan.bind(owned) for plan in (original, shared)]
for order in (("a", "b"), ("b", "a"), ("b",)):
    first, second = (fn(w=w, outputs=order) for fn in (a, b))
    assert tuple(first) == tuple(second) == order
    for key in order:
        np.testing.assert_array_equal(first[key], second[key])
    if len(order) == 2:
        assert second["a"].flags.writeable and second["b"].flags.writeable
        assert not np.shares_memory(second["a"], second["b"])
print("Two records vs shared, ms", time_pair(lambda: a(w=w), lambda: b(w=w)))

with duckdb.connect(config={"threads": 1}) as con:
    con.execute("create table d as select i/20. as x, i/21. as w from range(20) t(i)")
    X = ModelSpec.from_spec("~ x", output="XtX", materializer=XtX.FormulaicMaterializer,
                            materializer_params={"table": "d"}).get_model_matrix(con)
    calls = []
    generator = _core.rows_sql

    def capture(source, columns, inputs, ops, results, *rest):
        query = generator(source, columns, inputs, ops, results, *rest)
        calls.append((len(results), len(con.execute(query).description)))
        return query

    with patch.object(_core, "rows_sql", capture):
        first, second = (plan.bind(X)(w="w") for plan in (original, shared))
    for key in first:
        np.testing.assert_allclose(first[key], second[key], rtol=1e-13)
    assert calls == [(2, 8), (1, 4)]
    print("DuckDB (reductions, returned columns)", calls)

    # A sum requires the row set, even when none of the design columns are live.
    only_sum = XtX.design_prepare(selective, X, coefficients=None, rows=("u", "w"))
    with patch.object(_row_sql, "design_columns", wraps=_row_sql.design_columns) as projections, \
            patch.object(_core, "rows_sql", capture):
        np.testing.assert_allclose(only_sum(u="x", w="w", outputs="total")["total"], 9.5)
        print("Sum only, designs rendered", projections.call_count, "result columns", calls[-1][1])

n = 1000000
live = np.ones(n)
unused = np.ones(2 * n, dtype=np.float32)[::2]
step = XtX.design_prepare(selective, np.ones((n, 1)), coefficients=None, rows=("u", "w"))
copies = []
operand = _plan._row_operand


def observe(x):
    y = operand(x)
    if x is unused:
        copies.append(0 if np.shares_memory(x, y) else y.nbytes)
    return y


with patch.object(_plan, "_row_operand", observe):
    assert step(u=live, w=unused, outputs="total")["total"] == n
print("Unused input copy bytes", sum(copies))
print("Contiguous vs strided unused, ms",
      time_pair(lambda: step(u=live, w=live, outputs="total"),
                lambda: step(u=live, w=unused, outputs="total")))


def gram(X, w):
    return dict(G=X.T @ (w[:, None] * X))


def route(call):
    with ExitStack() as stack:
        hooks = {k: stack.enter_context(patch.object(_core, k, wraps=getattr(_core, k)))
                 for k in ("tile_expr", "gram", "gram_sel", "cross") if k != "gram" or hasattr(_core, k)}
        value = call()
        return value, [k for k in hooks if hooks[k].called]


data = pd.DataFrame(dict(x=rng.normal(size=1000), z=rng.normal(size=1000),
                         f=pd.Categorical(np.arange(1000) % 5)))
weights = rng.normal(size=1000)
for formula in ("~ x + z", "~ x * f"):
    design = ModelSpec.from_spec(formula, output="XtX", materializer=XtX.FormulaicMaterializer)
    D = design.get_model_matrix(data)
    run = XtX.design_prepare(gram, D, coefficients=None, rows="w")
    left, ordinary = route(lambda: gram(D, weights)["G"])
    right, prepared = route(lambda: run(w=weights)["G"])
    np.testing.assert_allclose(left, right, atol=1e-11, rtol=0)
    print(formula, "ordinary", ordinary, "prepared", prepared)
