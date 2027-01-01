"""Run the grouped and interaction measurements used by bench/grouped.R.

    THREADS=1 python bench/grouped.py
    THREADS=4 python bench/grouped.py .arch/study/main .arch/study/meta0

Give the study directories containing rev and src/python/src, or use the
current interpreter's XtX and set XTX_REVISION. XTX_SERIES=prototype labels
a prototype run (default production). CORE optionally sets a taskset CPU list.
Defaults are XTX_SECTION=all (groups and interaction), N=1000000, REPS=5,
ROUNDS=2. See notes/architecture/metadata/PROFILING.md for the TSV measures.
An absent prepared_api means that the build cannot supply the prepared rows.
"""
import os
from pathlib import Path
import runpy
import subprocess
import sys

worker = Path(__file__).resolve().parents[1] / "notes/architecture/metadata/bench.py"

if sys.argv[1:2] == ["--worker"]:
    # Verify the import before associating any timings with an archived commit.
    import XtX

    package = os.environ.get("XTX_BENCH_PACKAGE")
    if package and Path(XtX.__file__).resolve().parent != Path(package):
        sys.exit(f"Expected {package}, found {XtX.__file__}")
    if os.environ["XTX_SECTION"] == "groups" and not hasattr(XtX, "design_statistic"):
        print(f"{XtX.__file__} has no design_statistic(). Group measurements unavailable.", file=sys.stderr)
    else:
        del sys.argv[1]
        runpy.run_path(str(worker), run_name="__main__")
    sys.exit(0)

threads = os.getenv("THREADS", "1")
n = int(os.getenv("N", "1000000"))
reps = int(os.getenv("REPS", "5"))
rounds = int(os.getenv("ROUNDS", "2"))
section = os.getenv("XTX_SECTION", "all")
series = os.getenv("XTX_SERIES", "production")
parts = ("groups", "interaction")
if threads not in ("1", "4") or n < 64 or reps < 1 or rounds < 1:
    sys.exit("Expected THREADS=1 or 4, N >= 64, REPS and ROUNDS >= 1.")
if section not in ("all", *parts) or series not in ("production", "prototype"):
    sys.exit("Expected XTX_SECTION=all, groups or interaction and XTX_SERIES=production or prototype.")
if section != "all":
    parts = (section,)
limits = dict.fromkeys(("OPENBLAS_NUM_THREADS", "OPENBLAS_DEFAULT_NUM_THREADS", "OMP_NUM_THREADS",
                        "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                        "NUMEXPR_NUM_THREADS", "OMP_THREAD_LIMIT"), threads)
core = os.getenv("CORE")
pin = ["taskset", "-c", core] if core else []
cmd = [*pin, sys.executable, __file__, "--worker", threads, str(n), str(reps)]
builds = []
for path in sys.argv[1:]:
    root = Path(path).resolve()
    src = root / "src/python/src"
    builds.append((root.name, (root / "rev").read_text().strip(),
                   dict(PYTHONPATH=str(src), XTX_BENCH_PACKAGE=str(src / "XtX"))))
if not builds:
    revision = os.getenv("XTX_REVISION", "unknown")
    if revision == "unknown":
        print("Unlabelled installation. Set XTX_REVISION.", file=sys.stderr)
    builds.append(("XtX", revision, {}))

header = True
for r in range(1, rounds + 1):
    for label, revision, paths in (builds if r % 2 else reversed(builds)):
        for part in parts:
            env = dict(os.environ, **limits, **paths, OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE",
                       XTX_REVISION=revision, XTX_SECTION=part)
            lines = subprocess.check_output(cmd, env=env, text=True).splitlines()
            if not lines:
                continue  # unsupported section, reported by worker
            if len(lines) < 2 or not lines[0].startswith("revision\tlanguage\t"):
                sys.exit(f"Unexpected {label} {part} output")
            if header:
                print("series", "build", "round", "prepared_api", lines[0], sep="\t")
                header = False
            api = "present" if any("\tprepared_" in row for row in lines) else "absent"
            for row in lines[1:]:
                print(series, label, r, api, row, sep="\t")
