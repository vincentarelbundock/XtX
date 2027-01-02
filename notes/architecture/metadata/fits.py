"""Run matched, serial full fits against archived main. See FITS.md."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "study"))
from launch import PY, ROOT, run

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("build", nargs="+")
parser.add_argument("--threads", type=int, choices=(1, 4), required=True)
parser.add_argument("--blas", type=int, choices=(1, 4), help="BLAS threads (default: match XtX)")
parser.add_argument("--reps", type=int, default=3)
parser.add_argument("--rounds", type=int, default=1)
parser.add_argument("--rows", type=int, choices=(200_000, 5_000_000))
parser.add_argument("--factors", type=int, choices=(1, 2))
args = parser.parse_args()
t = args.threads
blas = args.blas or t
if min(args.reps, args.rounds) < 1 or any(not b.replace("-", "").replace("_", "").isalnum() for b in args.build):
    parser.error("Supply study build names and positive counts")
revs = {b: (ROOT / b / "rev").read_text().strip() for b in ["main", *args.build]}
if not revs["main"].startswith("4f94fb5e") or len(revs) != len(args.build) + 1:
    parser.error("Require archived main at 4f94fb5e and distinct study builds")
arms = [("main", "block"), ("main", "ordinary")] + [(b, m) for b in args.build for m in ("ordinary", "prepared")]
stem = ROOT / f"factor-fits-{'-'.join(args.build)}-t{t}-n{args.rows or 'both'}-f{args.factors or 'both'}"
if blas != t:
    stem = stem.with_name(f"{stem.name}-blas{blas}")
labels = "language build revision mode threads blas_threads n p steps rejected".split()
metrics = "build_ms setup_ms solve_ms total_ms peak_rss_kib max_coef_gap relative_loss_gap".split()
samples = {}


def measure(n, factors, dest):
    reference = None
    p = 101 if factors == 1 else 130
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        for i in range(args.rounds):
            for language in ("Python", "R"):
                for build, mode in (reversed(arms) if i % 2 else arms):
                    env = dict(XTX_FIT_MODE=mode, OMP_DYNAMIC="FALSE", MKL_DYNAMIC="FALSE",
                               OMP_WAIT_POLICY="PASSIVE", OMP_THREAD_LIMIT=str(t),
                               OPENBLAS_DEFAULT_NUM_THREADS=str(blas), NUMEXPR_NUM_THREADS=str(t))
                    if reference is None:
                        env["XTX_WRITE_FIXTURE"] = tmp
                    if language == "Python":
                        # study/fit.py takes the native API of the installation.
                        # XTX_FIT_MODE also lets the worker select ordinary calls.
                        cmd = [PY, HERE / "fit_worker.py", "--n", n, "--factors", factors,
                               "--method", "block" if build == "main" else "prepared",
                               "--threads", t, "--blas", blas, "--reps", args.reps]
                    else:
                        cmd = ["Rscript", "--vanilla", HERE / "fit_worker.R", n, factors, args.reps, t, tmp]
                    rows = run(build, cmd, t, blas, extra=env).splitlines()
                    if len(rows) != args.reps:
                        raise ValueError(f"Incomplete worker output for {language} {build} {mode}")
                    for rep, row in enumerate(rows, 1):
                        idx, build_ms, setup_ms, total_ms, peak, path, loss, *beta = row.split("\t")
                        b, loss = list(map(float, beta)), float(loss)
                        if int(idx) != rep or len(b) != p or not all(map(math.isfinite, [*b, loss])):
                            raise ValueError("Invalid fit output")
                        if reference is None:
                            reference = path, loss, b
                        first, value, coef = reference
                        gap = max(abs(x - y) for x, y in zip(b, coef))
                        relative = abs(loss - value) / (1 + abs(value))
                        if "r" not in path or path != first or max(relative, gap) >= 1e-9:
                            raise ValueError(f"{language} {build} {mode} n={n} p={p} {first=} {path=} {gap=} {relative=}")
                        key = language, build, revs[build], mode, t, blas, n, p, path.count("a"), path.count("r")
                        create, setup, total = map(float, (build_ms, setup_ms, total_ms))
                        values = create, setup, total - create - setup, total, int(float(peak)), gap, relative
                        dest.writerow((*key, i + 1, rep, path, loss, *values))
                        samples.setdefault(key, []).append(values)


with stem.with_suffix(".tsv").open("w") as stream:
    dest = csv.writer(stream, delimiter="\t", lineterminator="\n")
    dest.writerow(labels + ["round", "rep", "path", "loss"] + metrics)
    for n in ([args.rows] if args.rows else [200_000, 5_000_000]):
        for factors in ([args.factors] if args.factors else [1, 2]):
            measure(n, factors, dest)
            stream.flush()

with stem.with_suffix(".medians.tsv").open("w") as stream:
    dest = csv.writer(stream, delimiter="\t", lineterminator="\n")
    dest.writerow(labels + metrics)
    for key, rows in samples.items():
        stats = [(median if j < 4 else max)(col) for j, col in enumerate(zip(*rows))]
        dest.writerow((*key, *stats))
print(stem.with_suffix(".medians.tsv"))
