"""Run pinned profile panels and publish validated results."""
import argparse, csv, fcntl, hashlib, itertools, json, math, os, platform, sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
os.chdir(ROOT)
STUDY = ROOT / "notes/architecture/study"
BUILD = ROOT / ".arch/study/final"
sys.path.insert(0, str(STUDY))
for var in ("OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
from fixtures import generate
from memory import worker_env
from launch import PY, run

SEED, GROUPS, REPS = 4601, 64, 3
# Each process, including the dense baseline, gets the same CPU and BLAS budget.
CPUS = {1: "0", 4: "0,2,4,6"}
LIMIT = 2e-8
EXTRA = 6
METHODS = ("base-r", "xtx-r", "numpy", "xtx-python")
MODES = ("ready", "build")
LAYOUTS = ("mixed", "interaction", "continuous")
OPS = [
    ("plain", "Gram matrix", "Products", "Compute X′X."),
    ("gram", "Weighted Gram", "Products", "Compute X′WX for positive weights."),
    ("xty", "One response", "Products", "Compute X′y."),
    ("rhs", "Eight responses", "Products", "Compute X′Y for eight columns of Y."),
    ("selected", "Selected columns", "Products", "Take the weighted crossproduct of the first and last eight columns."),
    ("diagonal", "Weighted diagonal", "Products", "Extract the diagonal of X′WX using an operator or column sums."),
    ("xb", "One prediction", "Predictions", "Multiply X by a coefficient vector."),
    ("predict", "Eight predictions", "Predictions", "Multiply X by eight coefficient vectors at once."),
    ("quadratic", "Quadratic diagonal", "Predictions", "Compute the diagonal of XVX′ for positive definite V."),
    ("group", "Group totals", "Groups", "Sum each column within 64 groups."),
    ("means", "Group means", "Groups", "Average each column within 64 groups."),
    ("variance", "Group variances", "Groups", "Compute sample variances within 64 groups."),
    ("counts", "Group counts", "Groups", "Count observations in each of 64 groups."),
    ("cluster", "Clustered scores", "Groups", "Take the crossproduct of the grouped sums of X weighted by y."),
    ("prepared", "Prepared Gram", "Reuse", "Prepare a weighted Gram calculation in XtX. Dense methods use ordinary products."),
    ("both", "Two Gram matrices", "Reuse", "Compute X′X and X′WX together, using one prepared XtX call."),
    ("joint", "Joint products", "Reuse", "Compute X′WX and X′y together, using one prepared XtX call."),
    ("separate", "Separate products", "Reuse", "Compute X′WX and X′y as ordinary products."),
    ("operator", "One operator action", "Reuse", "Compute X′WXb. XtX builds and applies an operator inside the timer."),
    ("repeatop", "Eight operator actions", "Reuse", "Compute X′WXb for eight successive vectors. XtX builds one operator inside the timer."),
    ("logstep", "Logistic step", "Reuse", "Compute the unpenalized logistic score and information at fixed coefficients, using a prepared XtX call."),
    ("ols", "Least squares", "Fits", "Solve the normal equations for one response."),
    ("ridge", "Ridge regression", "Fits", "Solve the normal equations with a unit ridge penalty on every column."),
    ("qr", "QR regression", "Fits", "Solve least squares by QR for four responses."),
    ("logistic", "Logistic regression", "Fits", "Fit a unit-penalized logistic model by Newton iteration."),
    ("poisson", "Poisson regression", "Fits", "Fit a unit-penalized Poisson model with log link by Newton iteration."),
    ("center", "Center columns", "Matrices", "Subtract each column mean from that column."),
    ("dense", "Dense matrix", "Matrices", "Request a dense matrix. Already dense inputs may need no copy."),
    ("sparse", "Sparse matrix", "Matrices", "Request compressed sparse columns. Conversion for validation is outside the timer."),
]
IDS = [op[0] for op in OPS]
# The five primary comparisons from the study get its largest row count.
PILOT = ["gram", "rhs", "group", "joint", "separate"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metadata():
    manifest = BUILD / "sources.sha256"
    for line in manifest.read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        if digest(BUILD / "src" / name) != expected:
            raise ValueError(f"Archived source changed: {name}")
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    return dict(revision=(BUILD / "rev").read_text().strip(), sourceHash=digest(manifest),
                box=cpu, platform=f"{platform.system()} {platform.release()}",
                threads=list(CPUS), blas="matched", cpus=CPUS, groups=GROUPS, reps=REPS, extra=EXTRA, seed=SEED,
                timing="Median milliseconds per call across three or nine batches.",
                memory="One warm call in a separate process. Peak extra and cumulative heap bytes "
                       "on the calling thread, measured with jemalloc.")


def fixtures(folder, n, p, layout):
    generate(folder, n, p, layout, SEED, GROUPS)
    rng = np.random.default_rng(SEED + 1)
    B = rng.normal(size=(p, 8)) / np.sqrt(p)
    A = rng.normal(size=(p, p))
    for name, values in dict(B=B, V=np.eye(p) + A.T @ A / p,
                             outcome=rng.binomial(1, .45, n), counts=rng.poisson(1.1, n)).items():
        np.asarray(values, dtype=np.float64).ravel(order="F").tofile(folder / name)


def lengths(n, p):
    return dict(plain=p*p, gram=p*p, xty=p, rhs=p*8, xb=n, predict=n*8, quadratic=n,
                selected=64, group=GROUPS*p, means=GROUPS*p, variance=GROUPS*p, counts=GROUPS,
                prepared=p*p, both=2*p*p, joint=p*p+p, separate=p*p+p, operator=p, repeatop=p*8,
                cluster=p*p, ols=p, ridge=p, logistic=p, poisson=p, logstep=p+p*p,
                qr=p*4, center=n*p, dense=n*p, sparse=n*p, diagonal=p)


def compare(path, reference, length):
    if path.stat().st_size != 8 * length or reference.stat().st_size != 8 * length:
        raise ValueError(f"Wrong output length: {path}")
    maximum = 0.
    with path.open("rb") as result, reference.open("rb") as base:
        for start in range(0, length, 65536):
            count = min(length - start, 65536)
            x = np.fromfile(result, dtype=np.float64, count=count)
            y = np.fromfile(base, dtype=np.float64, count=count)
            error = np.abs(x - y) / (1 + np.abs(y))
            if not np.all(error < LIMIT):
                i = int(np.argmax(error))
                raise ValueError(f"{path} at offset {start+i}: {x[i]} vs base R {y[i]}")
            maximum = max(maximum, float(error.max()))
    return maximum


def thread_env(threads):
    # Idle OpenMP and BLAS pools should yield the pinned cores to each other.
    return dict(OMP_DYNAMIC="FALSE", OMP_THREAD_LIMIT=str(threads), OMP_WAIT_POLICY="PASSIVE",
                OPENBLAS_THREAD_TIMEOUT="1", OPENBLAS_DEFAULT_NUM_THREADS=str(threads),
                MKL_DYNAMIC="FALSE", NUMEXPR_NUM_THREADS=str(threads))


def worker(folder, layout, n, p, method, ops, reps, threads, extra=None):
    cmd = ["Rscript", "--vanilla", HERE / "panel.R"] if method.endswith("-r") else [PY, HERE / "panel.py"]
    args = [folder, layout, n, p, threads, reps, method, "both", ",".join(ops)]
    return run(BUILD.name, cmd + args, threads, blas=threads, cpus=CPUS[threads],
               extra={**thread_env(threads), **(extra or {})})


def memory_panel(folder, layout, n, p, method, ops, threads, rows, env):
    pending = {(r["mode"], r["op"]): r for r in rows}
    output = worker(folder, layout, n, p, method, ops, 0, threads, env)
    for line in output.splitlines():
        mode, op, peak, allocated = line.split("\t")
        if not 0 <= int(peak) <= int(allocated):
            raise ValueError(line)
        pending.pop((mode, op)).update(peak_bytes=int(peak), allocated_bytes=int(allocated))
    if pending:
        raise ValueError(f"Missing heap measurements: {pending.keys()}")


def panel(folder, layout, n, p, method, ops, reps, threads, *, baseline=False):
    output = worker(folder, layout, n, p, method, ops, reps, threads)
    samples = {}
    for line in output.splitlines():
        mode, op, rep, batch, ms = line.split("\t")
        key = mode, op, int(rep)
        if key in samples or int(batch) < 1 or not (0 < float(ms) < math.inf):
            raise ValueError(line)
        samples[key] = float(ms), int(batch)
    rows = []
    for mode, op in itertools.product(MODES, ops):
        path = folder / f"check-{mode}-{op}"
        reference = folder / f"base-{op}"
        if baseline and mode == "ready":
            path.replace(reference)
            path = reference
        error = compare(path, reference, lengths(n, p)[op])
        if path != reference:
            path.unlink()
        raw = {}
        times = []
        for i in range(1, reps + 1):
            ms, batch = samples.pop((mode, op, i))
            times.append(ms)
            raw[f"ms{i}"], raw[f"batch{i}"] = ms, batch
        rows.append(dict(op=op, layout=layout, n=n, p=p, threads=threads, method=method,
                         mode=mode, ms=median(times), low=min(times), high=max(times),
                         reps=reps, error=error, **raw))
    if samples:
        raise ValueError(f"Unexpected timing lines: {samples.keys()}")
    return rows


def short_or_variable(rows):
    return {r["op"] for r in rows if r["ms"] < 15 or r["high"] > 3 * r["low"]}


def confirm(folder, layout, n, p, method, rows, threads):
    # Treat both modes alike, irrespective of which was faster.
    selected = short_or_variable(rows)
    if not selected:
        return
    more = panel(folder, layout, n, p, method, [op for op in IDS if op in selected], EXTRA, threads)
    original = {(r["op"], r["mode"]): r for r in rows}
    for r in more:
        old = original[r["op"], r["mode"]]
        for i in range(1, EXTRA + 1):
            for col in ("ms", "batch"):
                old[f"{col}{REPS+i}"] = r[f"{col}{i}"]
        times = [old[f"ms{i}"] for i in range(1, REPS + EXTRA + 1)]
        old.update(ms=median(times), low=min(times), high=max(times), reps=len(times),
                   error=max(old["error"], r["error"]))


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def publish(dest, rows, meta):
    dest.mkdir(parents=True, exist_ok=True)
    csv_path, js_path = dest / "results.csv.tmp", dest / "results.js.tmp"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=max(rows, key=len).keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    meta.update(date=now(), maxError=max(r["error"] for r in rows))
    ops = [dict(id=i, label=l, family=f, description=d) for i, l, f, d in OPS]
    compact = [{k: v for k, v in r.items() if not k[-1].isdigit()} for r in rows]
    data = dict(meta=meta, operations=ops, rows=compact)
    js_path.write_text("window.XTX_PROFILE = " + json.dumps(data, ensure_ascii=False, allow_nan=False) + ";\n")
    csv_path.replace(dest / "results.csv")
    js_path.replace(dest / "results.js")


def main():
    global BUILD
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default=BUILD.name, help="Name of the build under .arch/study")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if not args.archive or args.archive in (".", "..") or Path(args.archive).name != args.archive:
        parser.error("--archive must be a build name")
    BUILD = BUILD.with_name(args.archive)
    home = ROOT / ".arch/profile"
    work = home / ("smoke" if args.smoke else "full")
    work.mkdir(parents=True, exist_ok=True)
    lock = (home / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def log(message):
        line = f"{now()} {message}"
        print(line, flush=True)
        with (work / "progress.log").open("a") as f:
            print(line, file=f)

    meta = metadata()
    profile = worker_env(work)
    sources = [Path(__file__), HERE / "panel.R", HERE / "panel.py", STUDY / "fixtures.py",
               HERE / "memory.c", HERE / "memory.R", HERE / "memory.py",
               STUDY / "launch.py", BUILD / "lib/XtX/libs/XtX.so",
               next((BUILD / "src/python/src/XtX").glob("_core*.so"))]
    key = json.dumps([meta, profile["LD_PRELOAD"], *map(digest, sources)])
    cache = work / hashlib.sha256(key.encode()).hexdigest()
    log(f"Build {meta['revision']} cache {cache.name}")
    rows = []
    sizes = [2048] if args.smoke else [2048, 20000, 100000, 1_000_000]
    widths = [16] if args.smoke else [16, 128]
    for n, p, layout, threads in itertools.product(sizes, widths, LAYOUTS, CPUS):
        name = f"{layout}-{n}-{p}-{threads}t"
        folder = cache / name
        generated = False
        for method in METHODS:
            path = folder / f"{method}.json"
            if path.exists():
                log(f"{name} {method} cached")
                rows.extend(json.loads(path.read_text()))
                continue
            log(f"{name} {method} starting")
            if not generated:
                fixtures(folder, n, p, layout)
                generated = True
            for old in folder.glob("check-*"):
                old.unlink()
            ops = PILOT if n == 1_000_000 else IDS
            checked = panel(folder, layout, n, p, method, ops, REPS, threads, baseline=method == "base-r")
            confirm(folder, layout, n, p, method, checked, threads)
            memory_panel(folder, layout, n, p, method, ops, threads, checked, profile)
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(checked, allow_nan=False))
            temp.replace(path)
            rows.extend(checked)
            log(f"{name} {method} verified max error {max(r['error'] for r in checked):.3g}")
        for file in folder.iterdir():
            if file.is_file() and file.suffix != ".json":
                file.unlink()
    expected = {(n, p, layout, threads, method, mode, op)
                for n, p, layout, threads, method, mode in
                itertools.product(sizes, widths, LAYOUTS, CPUS, METHODS, MODES)
                for op in (PILOT if n == 1_000_000 else IDS)}
    actual = {(r["n"], r["p"], r["layout"], r["threads"], r["method"], r["mode"], r["op"]) for r in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError("Incomplete or duplicate benchmark grid")
    dest = work if args.smoke else ROOT / "website/explorer"
    publish(dest, rows, meta)
    log(f"Published {len(rows)} rows to {dest.name}")


if __name__ == "__main__":
    main()
