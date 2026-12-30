"""Compare a 32-set baseline with the installed planner in the same process.

See README.md for the one-line experimental change. Run on an idle machine.
"""

import importlib.util
import json
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import duckdb
import numpy as np

from probes import design
from XtX import _core


def prepare(con, factors, numeric, rows):
    groups = [f"f{i}" for i in range(factors)]
    numbers = [f"x{i}" for i in range(numeric)]
    cols = [f"(hash(i+{j * 171119})%8)::VARCHAR AS {g}" for j, g in enumerate(groups)]
    cols += [f"(hash(i+{j * 215413})%1001)::DOUBLE/1001 AS {x}" for j, x in enumerate(numbers)]
    con.execute(f"CREATE OR REPLACE TABLE d AS SELECT {', '.join(cols)} FROM range({rows}) t(i)")
    d = design(con, "~ " + " + ".join(groups + numbers), "d")
    assert d.p == 1 + 7 * factors + numeric
    return d


def compare(con, planners, factors, numeric, rows):
    d = prepare(con, factors, numeric, rows)

    def run(idx):
        with patch.object(_core, "sql_request", planners[idx]):
            start = time.process_time()
            gram = d.crossprod()
            return gram, 1000 * (time.process_time() - start)

    reference, _ = run(0)
    trial, _ = run(1)
    plain, sparse = d._log[-2:]
    assert "GROUPING SETS" in plain and "UNION ALL BY NAME" in sparse
    np.testing.assert_allclose(trial, reference, rtol=1e-10, atol=1e-8)
    timings = [[], []]
    for j in range(5):
        for k in (j % 2, 1 - j % 2):
            result, ms = run(k)
            np.testing.assert_allclose(result, reference, rtol=1e-10, atol=1e-8)
            timings[k].append(ms)
    print(factors, numeric, rows, "median CPU ms", np.median(timings, axis=1).round(2),
          "max abs difference", np.abs(reference - trial).max(), flush=True)


def profile(planner, factors, rows):
    # New connection per measurement. Profile only the SQL for the Gram matrix.
    with TemporaryDirectory() as tmp:
        config = {"threads": 1, "temp_directory": tmp, "memory_limit": "512MB"}
        with duckdb.connect(config=config) as con:
            d = prepare(con, factors, 10, rows)
            req = ([], None, None, True, False, True, None)
            sql, = planner(d._desc, "moments", req, "duckdb", False)[1]
            path = Path(tmp) / "profile.json"
            con.execute("SET enable_profiling='json'")
            con.execute("SET profiling_output=?", [str(path)])
            con.execute(sql).df()
            system = json.loads(path.read_text())["system"]
            return round(system["peak_buffer_memory"] / 2**20, 2), system["total_bytes_spilled"]


if __name__ == "__main__":
    spec = importlib.util.spec_from_file_location("trial._core", sys.argv[1])
    other = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(other)
    planners = [other.sql_request, _core.sql_request]
    print("DuckDB", duckdb.__version__, other.__file__, _core.__file__)
    with duckdb.connect(config={"threads": 1}) as con:
        for factors, numeric in [(9, 10), (9, 4), (11, 10)]:
            for rows in (1_000, 100_000):
                compare(con, planners, factors, numeric, rows)
    for rows in (1_000, 100_000, 500_000):
        for factors in (9, 11):
            print(factors, rows, "(peak buffer MiB, bytes spilled)",
                  [profile(p, factors, rows) for p in planners], flush=True)
