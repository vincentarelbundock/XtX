# Run the Python benchmarks and save their results in results/, as run.R
# does for R:
#
#   python website/benchmarks/python/run.py               # every benchmark
#   python website/benchmarks/python/run.py operations    # only these
#   BENCH_SIZE=quick python website/benchmarks/python/run.py   # quick check
#
# Each benchmark runs in a fresh Python process, on top of setup.py, with
# the BLAS and XtX on one thread, and leaves its results in a data frame,
# `result`, saved as results/python_<name>.csv. Quick results never go to
# results/: they go to $BENCH_OUT/python (default $TMPDIR/xtx-bench-quick).
# The website reads these files and never runs a benchmark itself.
import os
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
scripts = sorted(p.stem for p in here.glob("*.py") if p.stem not in ("setup", "run"))

if len(sys.argv) > 2 and sys.argv[1] == "--one":
    # Worker: one benchmark in this process
    name = sys.argv[2]
    ns: dict = {}
    exec(compile((here / "setup.py").read_text(), "setup.py", "exec"), ns)
    exec(compile((here / f"{name}.py").read_text(), f"{name}.py", "exec"), ns)
    ns["result"].to_csv(Path(os.environ["BENCH_RESULTS"]) / f"python_{name}.csv", index=False)
    sys.exit(0)

size = os.environ.get("BENCH_SIZE", "full")
if size not in ("full", "quick"):
    sys.exit(f'BENCH_SIZE must be "full" or "quick", not "{size}"')
wanted = sys.argv[1:] or scripts
unknown = set(wanted) - set(scripts)
if unknown:
    sys.exit(f"unknown benchmark(s): {', '.join(sorted(unknown))}")
if size == "full":
    results = here.parent / "results"
else:
    out = os.environ.get("BENCH_OUT") or str(Path(os.environ.get("TMPDIR", "/tmp")) / "xtx-bench-quick")
    results = Path(out) / "python"
results.mkdir(parents=True, exist_ok=True)

env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
           BENCH_SIZE=size, BENCH_RESULTS=str(results))
for name in wanted:
    print("running", name, flush=True)
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "--one", name], env=env, check=True)

import datetime
import platform

import formulaic
import numpy as np
import pandas as pd
import scipy

import XtX

blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
(results / "python_machine.txt").write_text("\n".join([
    f"Python {platform.python_version()}",
    f"cores: {os.cpu_count()}",
    f"BLAS: {blas.get('name')} {blas.get('version', '')} (one thread)",
    f"numpy {np.__version__}, scipy {scipy.__version__}, pandas {pd.__version__}, "
    f"formulaic {formulaic.__version__}, XtX {XtX.__version__}",
    f"run: {datetime.date.today()}" + (" (quick: BENCH_SIZE=quick)" if size == "quick" else ""),
]) + "\n")
if size == "quick":
    print("quick results in", results)
