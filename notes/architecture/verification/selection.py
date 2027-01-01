"""From the worktree root, after ulimit -c 0:
python/.venv/bin/python notes/architecture/verification/selection.py unify0 unifyJ

Each TSV row is one first use in a fresh process, after constructing the
design and resolving factor levels. Build names come from .arch/study.
Generate lazy SQL only, never fetch the projected rows. Local Gram includes
conversion of the selected input, with the column view already constructed.

Linux peak_delta_kib is the increase in VmHWM. Reset the worker's high-water
mark to its current RSS first if permitted. Without a reset, setup can hide
a later peak. Reusing resident pages can give zero growth in either case.
host_peak_bytes is a separate indicator of temporary storage, not RSS.
Python traces Python and participating NumPy allocations. R counts growth
in peak vector cells. Neither measures all native scratch space.
"""
import gc
import os
from pathlib import Path
import subprocess
import sys
import tracemalloc


def memory():
    with open("/proc/self/status") as status:
        fields = {s.split()[0]: int(s.split()[1]) for s in status if s.startswith(("VmRSS:", "VmHWM:"))}
    return fields["VmRSS:"], fields["VmHWM:"]


def worker(case):
    import numpy as np
    import XtX

    XtX.options(threads=1)
    assert XtX.options()["threads"] == 1
    assert XtX._core.__file__.startswith(os.environ["XTX_EXPECT"] + "/")
    if case == "sql_columns":
        import duckdb
        from formulaic import model_matrix
        from XtX._remote_columns import design_columns

        n, p = 2048, 2049
        con = duckdb.connect(config={"threads": 1})
        con.execute("CREATE TABLE obs AS SELECT CAST(i AS VARCHAR) AS f, i::DOUBLE AS x "
                    f"FROM range({n}) t(i)")
        D = model_matrix("~ 0 + f + x", con, materializer=XtX.FormulaicMaterializer,
                         materializer_params={"table": "obs"}).__wrapped__
        assert D.p == p and any(c.cmap is not None for t in D._structure.terms for c in t.components)
        k, call = p, lambda: design_columns(D)
    else:
        n, p, k = 100_000, 256, 3
        i = np.arange(1, n + 1)
        A = np.column_stack([((i * j) % 101 - 50) / 32 for j in (17, 23, 37)])
        M = np.ones((n, p), order="C")
        M[:, :k] = A
        # from_array would convert the C-order input before the measurement.
        D = XtX.Design(dense=M)
        assert D._dense.flags.c_contiguous and np.shares_memory(D._dense, M)
        take = [2, 0, 1]
        call = D[:, take].crossprod

    gc.collect()
    try:
        Path("/proc/self/clear_refs").write_text("5\n")
        reset = 1
    except OSError:
        reset = 0
    rss, before = memory()
    tracemalloc.start()
    result = call()
    host = tracemalloc.get_traced_memory()[1]
    resident, peak = memory()
    tracemalloc.stop()
    if case == "sql_columns":
        assert len(result._sql) == k
        con.close()
    else:
        ref = A[:, take]
        np.testing.assert_array_equal(result, ref.T @ ref)
    print(n, p, k, reset, rss, before, resident, peak, peak - before, "tracemalloc", host, sep="\t")


def driver(builds):
    if not builds or any(not b.replace("-", "").replace("_", "").isalnum() for b in builds):
        raise SystemExit("Supply build names under .arch/study")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE")
    for key in ("XTX_THREADS", "OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
                "OPENBLAS_DEFAULT_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "POLARS_MAX_THREADS"):
        env[key] = "1"
    script = Path(__file__).resolve()
    workers = {"R": ["Rscript", "--vanilla", script.with_suffix(".R")],
               "Python": [sys.executable, script, "--worker"]}
    print("build", "revision", "language", "case", "threads", "n", "p", "k", "reset",
          "rss_before_kib", "peak_before_kib", "rss_after_kib", "peak_after_kib",
          "peak_delta_kib", "host_counter", "host_peak_bytes", sep="\t", flush=True)
    for case in ("sql_columns", "gram3"):
        for lang, cmd in workers.items():
            for name in builds:
                root = Path(".arch/study", name).resolve()
                rev = (root / "rev").read_text().strip()[:8]
                env.update(XTX_EXPECT=str(root), PYTHONPATH=str(root / "src/python/src"),
                           R_LIBS=str(root / "lib"))
                row = subprocess.check_output([*cmd, case], env=env, text=True).strip()
                if len(row.split("\t")) != 11 or "\n" in row:
                    raise ValueError(f"Unexpected output from {name} {lang} {case}: {row!r}")
                print(name, rev, lang, case, 1, row, sep="\t", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(sys.argv[2])
    else:
        driver(sys.argv[1:])
