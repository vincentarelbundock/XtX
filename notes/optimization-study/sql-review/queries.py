"""Compare production DuckDB plans with and without each optimization."""
from statistics import median
from time import perf_counter
from timeit import repeat

import duckdb
import numpy as np
import pandas as pd

from probes import design
from XtX import _core


def compare(con, original, trial, verify):
    def run(statement):
        return con.execute(statement).fetchdf()

    verify(run(original), run(trial))
    times = [[], []]
    for j in range(5):
        for arm in (j % 2, 1 - j % 2):
            start = perf_counter()
            run((original, trial)[arm])
            times[arm].append((perf_counter() - start) * 1000)
    print("SQL bytes", len(original), len(trial), "median ms", *(round(median(t), 1) for t in times))


def preflight(con):
    cols = [f"x{i}" for i in range(80)]
    con.execute("CREATE TABLE wide AS SELECT " + ", ".join(f"42.0::DOUBLE AS {x}" for x in cols))
    d = design(con, "~ 0 + " + " + ".join(cols), "wide")
    assert d.p == 80
    req = ([], "1.0", None, True, False, None)
    base, (sql,), _, _, _, _ = _core.sql_request(d._kw, d._desc, "moments", req)
    for q, base_only in [(sql, False), (base, True)]:
        assert _core.sql_fusible(q, base_only)
        times = repeat(lambda: _core.sql_fusible(q, base_only), number=3, repeat=3)
        print("fusion scheduling", len(q), "bytes, median ms", round(median(times) * 1000 / 3, 3))


def responses(con):
    ys = [f"y{i}" for i in range(64)]
    cols = [f"cos(i + {i}) AS {y}" for i, y in enumerate(ys)]
    con.execute("CREATE TABLE responses AS SELECT sin(i) AS x, " + ", ".join(cols) + " FROM range(100000) t(i)")
    d = design(con, "~ x", "responses")
    _ = d.T @ ys
    req = ([f"s.{y}" for y in ys], None, None, False, False, None)
    _, (sql,), _, items, roles, _ = _core.sql_request(d._kw, d._desc, "moments", req)
    _, (trial,), _, _, _, _ = _core.sql_request(d._kw, d._desc, "moments", req + (False,))
    assert d._log[-1] == trial
    # In this numeric-only design Y'Y occupies the last 2,080 slots, without sharing.
    keep = max(m for (_, m, _), (role, _, _) in zip(items, roles) if role != 9)
    discard = {m for (_, m, _), (role, _, _) in zip(items, roles) if role == 9}
    assert discard == set(range(keep + 1, keep + 2081))
    print("responses, columns", keep + len(discard), keep)
    compare(con, sql, trial, lambda a, b: pd.testing.assert_frame_equal(a.iloc[:, :keep], b))


def grouping_sets(con, nf, nx):
    fs, xs = [f"g{i}" for i in range(nf)], [f"x{i}" for i in range(nx)]
    cols = [f"CAST(hash(i*1000+{j})%10 AS VARCHAR) AS {name}" for j, name in enumerate(fs)]
    cols += [f"sin({j}+i) AS {name}" for j, name in enumerate(xs)]
    con.execute("CREATE OR REPLACE TABLE d AS SELECT " + ", ".join(cols) + " FROM range(200000) t(i)")
    d = design(con, "~ " + " + ".join(fs + xs))
    assert d.p == 1 + 9 * nf + nx
    req = ([], None, None, True, False, None)
    base, (sql,), (masks,), items, _, _ = _core.sql_request(d._kw, d._desc, "moments", req)
    other, (trial,), trial_masks, trial_items, _, _ = _core.sql_request(
        d._kw, d._desc, "moments", req, "duckdb", True)
    assert other == base and trial_masks[0] == masks and trial_items == items
    assert (trial == sql) == (nf == 4)
    keys = [f"__xtx_c{i + 1}" for i in range(nf)]
    used = {(m, owner) for _, m, owner in items}
    aggs = {m for m, owner in used}

    def verify(a, b):
        order = ["__xtx_gs", *keys]
        a, b = (df.sort_values(order).reset_index(drop=True) for df in (a, b))
        pd.testing.assert_frame_equal(a[order], b[order], check_dtype=False)
        for m, owner in used:
            rows, col = a["__xtx_gs"] == masks[owner - 1], f"__xtx_m{m}"
            np.testing.assert_allclose(a.loc[rows, col], b.loc[rows, col], rtol=1e-10, atol=1e-10)

    print("factors", nf, "numeric", nx, "aggregate slots", len(masks) * len(aggs), "used", len(used),
          "unchanged" if sql == trial else "pruned")
    compare(con, sql, trial, verify)


if __name__ == "__main__":
    print("DuckDB", duckdb.__version__)
    with duckdb.connect(config={"threads": 1}) as con:
        preflight(con)
        responses(con)
        grouping_sets(con, 4, 3)
        grouping_sets(con, 6, 12)
