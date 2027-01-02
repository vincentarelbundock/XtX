"""From the repo root: python/.venv/bin/python notes/architecture/study/compare.py BUILD

Set XTX_PROFILE_THREADS to 1 or 4 for matched XtX and BLAS threads.
Use the archived main and BUILD installations. Alternate process order, recording
every post-warmup call. Ordinary products reuse a design. Fits rebuild it and
include binding, Newton solves and objective-only backtracking from zero or b[0] = 3.
Outputs are raw TSV and median TSV in .arch/study. No timing cutoffs.
"""
import argparse
import csv
import os
from statistics import median
import tempfile
from pathlib import Path
import sys

threads = int(os.environ.get("XTX_PROFILE_THREADS", "4"))
if threads not in (1, 4):
    raise ValueError("XTX_PROFILE_THREADS must be 1 or 4")
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = str(threads)
from fixtures import generate
from launch import HERE, ROOT, PY, run
sys.path.insert(0, str(HERE.parents[2] / "website/benchmarks/profile"))
from memory import worker_env

# Keep idle BLAS and OpenMP pools from competing on the four pinned cores.
os.environ.update(OMP_WAIT_POLICY="PASSIVE", OPENBLAS_THREAD_TIMEOUT="1",
                  OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE", OMP_THREAD_LIMIT=str(threads),
                  NUMEXPR_NUM_THREADS=str(threads), OPENBLAS_DEFAULT_NUM_THREADS=str(threads))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("build")
parser.add_argument("--rounds", type=int, default=2)
parser.add_argument("--reps", type=int, default=3)
args = parser.parse_args()
if min(args.rounds, args.reps) <= 0 or not args.build.replace("-", "").replace("_", "").isalnum():
    parser.error("Supply a study build name and positive counts")
revisions = {name: (ROOT / name / "rev").read_text().strip() for name in ("main", args.build)}
if not revisions["main"].startswith("4f94fb5e") or len(revisions) != 2:
    parser.error("Require archived main at 4f94fb5e and a separate candidate")

commands = {"R": ["Rscript", "--vanilla", HERE / "comparison.R"], "Python": [PY, HERE / "comparison.py"]}
out = ROOT / ("comparison-" + args.build + ("-t1" if threads == 1 else ""))
columns = "language build revision layout n p op".split()
samples, memory = {}, {}
with tempfile.TemporaryDirectory(dir=ROOT) as tmp, out.with_suffix(".tsv").open("w") as stream:
    raw = csv.writer(stream, delimiter="\t", lineterminator="\n")
    raw.writerow(columns + "round rep ms max_scaled_error steps rejected peak_rss_kib".split())
    profile = worker_env(Path(tmp))
    paths = []
    for layout, n in (("mixed", 100000), ("interaction", 100000), ("continuous", 20000)):
        path = os.path.join(tmp, f"{layout}-{n}-128")
        generate(path, n, 128, layout, seed=2027, groups=64)
        paths.append(path)
    run("main", commands["Python"] + ["reference", 0, *paths], threads, threads)
    for path in paths:
        for i in range(args.rounds):
            for language, command in commands.items():
                order = list(revisions)
                if i % 2:
                    order.reverse()
                for build in order:
                    mode = "block" if build == "main" else "prepared"
                    result = run(build, command + [mode, args.reps, path], threads, threads)
                    trajectory = {}
                    for line in result.splitlines():
                        layout, n, p, op, rep, ms, error, steps, rejects, rss = line.split("\t")
                        key = language, build, revisions[build], layout, n, p, op
                        trajectory[op, rep] = steps, rejects
                        raw.writerow((*key, i + 1, rep, ms, error, steps, rejects, rss))
                        samples.setdefault(key, []).append((float(ms), float(error), steps, rejects, int(rss)))
                    if len(trajectory) != 5 * args.reps:
                        raise ValueError("Incomplete worker output")
                    if build == order[0]:
                        first = trajectory
                    elif first != trajectory:
                        raise ValueError(f"Different convergence histories for {language} {layout}")
                    stream.flush()
                    if i == 0:
                        heap = run(build, command + [mode, 0, path], threads, threads, extra=profile)
                        for line in heap.splitlines():
                            layout, op, peak, allocated = line.split("\t")
                            memory[language, build, layout, op] = int(peak), int(allocated)

with out.with_suffix(".medians.tsv").open("w") as stream:
    summary = csv.writer(stream, delimiter="\t", lineterminator="\n")
    summary.writerow(columns + "median_ms max_scaled_error steps rejected peak_rss_kib peak_bytes allocated_bytes".split())
    for key, rows in samples.items():
        ms, errors, steps, rejects, rss = zip(*rows)
        if len(set(steps)) != 1 or len(set(rejects)) != 1:
            raise ValueError(f"Inconsistent convergence in {key}")
        language, build, _, layout, _, _, op = key
        summary.writerow((*key, median(ms), max(errors), steps[0], rejects[0], max(rss),
                          *memory[language, build, layout, op]))
print(out.with_suffix(".medians.tsv"))
