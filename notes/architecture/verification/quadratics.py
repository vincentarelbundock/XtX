"""Shared quadratic probes. Set R_LIBS and PYTHONPATH as for oracle.py.
ulimit -c 0
XTX_THREADS=1 python/.venv/bin/python notes/architecture/verification/quadratics.py
Repeat with XTX_THREADS=4.
"""
from fractions import Fraction as F
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ALL = [0, 1, 2, 3, 4]
ENC = np.array([[1., 0.], [0., 1.], [-1., -1.]])
D = 2.**-27
X = np.array([1., -1., 0., 1.5, .5, -1.5, 1+D, 3., -2.])
M = np.column_stack((np.ones(len(X)), X, np.ones(len(X)), ENC[np.arange(len(X)) % 3]))


def cases():
    # Columns 0 and 2 are ones. Every selection retains the leading one.
    h = 2.**100
    top = sys.float_info.max
    yield "projection", ALL, {(0, 0): h, (1, 0): 1, (2, 0): -h}
    yield "sum", ALL, {(0, 0): h, (0, 1): 1, (0, 2): -h}
    yield "signed", ALL, {(0, 0): h, (3, 0): 1, (4, 0): -1, (2, 0): -h}
    yield "selected", [0, 4, 1, 2], {(0, 0): -h, (0, 1): 1, (0, 2): -1, (0, 3): h}
    yield "repeat", [0, 1, 3, 1], {(1, 1): h, (2, 1): 1, (3, 1): -h}
    yield "range", [0, 2, 0], {(0, 0): top, (1, 0): top, (2, 0): -top}
    yield "sum_range", [0, 2, 0], {(0, 0): top, (0, 1): top, (0, 2): -top}
    yield "residual", ALL, {(1, 0): 1-D, (2, 0): -1}
    yield "tiny", ALL, {(0, 1): 2.**-1074}
    # The halfway projection rounds to one. At x = 1+D the next case
    # also returns zero because (1-D)*(1+D) rounds before summation.
    yield "round_projection", ALL, {(0, 0): 1, (2, 0): 2.**-53, (0, 2): -1}
    # The last addend breaks the tie. Compensating only the final sum
    # or rounding the dot's low term too early can erase the residual.
    yield "break_tie", [0, 2, 0], {(0, 0): 1, (1, 0): 2.**-53, (2, 0): 2.**-107, (0, 1): -1}
    yield "round_product", ALL, {(0, 0): -1, (0, 1): 1-D}
    yield "routine", ALL, {(i, j): ((7*i+3*j) % 13-6)/11 for i in ALL for j in ALL}


def fixtures(root):
    # Isolate a projection by sending its column to the intercept, and
    # its rounded product by retaining just that column in its own place.
    # These are public quadratic calls, independent of host matrix multiply.
    X.astype("<f8").tofile(root / "x")
    targets = {}
    with (root / "manifest").open("w") as manifest:
        for name, cols, entries in cases():
            p = len(cols)
            V = np.zeros((p, p))
            for pos, value in entries.items():
                V[pos] = value
            probes = {"sum": V}
            for j in np.flatnonzero(V.any(axis=0)):
                for stage, dst in (("projection", 0), ("product", j)):
                    W = np.zeros_like(V)
                    W[:, dst] = V[:, j]
                    probes[f"{stage}{j}"] = W
            for stage, W in probes.items():
                key = name + "." + stage
                print(key, *(j+1 for j in cols), file=manifest)
                W.astype("<f8").tofile(root / key)
                targets[key] = [reference(x, W) for x in M[:, cols]]
    return targets


def reference(x, V):
    # Exact real inputs, one binary64 rounding after each inner dot and
    # multiply. Keep the final sum exact until the comparison.
    x = list(map(F, map(float, x)))
    terms = []
    for col, a in zip(V.T, x):
        dot = sum(t*F(float(v)) for t, v in zip(x, col))
        terms.append(F(float(F(float(dot))*a)))
    return sum(terms, F(0)), sum(map(abs, terms), F(0))


def python_cases(root):
    import XtX
    XtX.options(threads=int(os.environ["XTX_THREADS"]))
    blocks = XtX.from_blocks([
        dict(names=["one"]), dict(names=["x"], values=[X]),
        dict(names=["z"], values=[np.ones(len(X))]),
        dict(names=["a", "b"], codes=np.arange(len(X)) % 3, encoding=ENC),
    ], n=len(X))
    designs = dict(raw=M, dense=XtX.from_array(M), structured=blocks)
    for line in (root / "manifest").read_text().splitlines():
        key, *columns = line.split()
        cols = [int(j)-1 for j in columns]
        V = np.fromfile(root / key, "<f8").reshape(len(cols), -1)
        for layout, base in designs.items():
            A = base if cols == ALL else base[:, cols]
            if layout == "raw":
                A = np.asfortranarray(A)
            z = np.asarray(XtX.quadratic_diagonal(A, V))
            if z.shape != X.shape:
                raise ValueError((layout, key, z.shape))
            print(layout+"."+key, z.shape[0], " ".join(float(t).hex() for t in z), sep="\t")


def check(host, threads, text, targets):
    pending = {(layout, k) for layout in ("raw", "dense", "structured") for k in targets}
    worst = dict(projection=0., product=0., sum=0.)
    cells = exact = 0
    delta = F(1, 2**26)
    for line in text.splitlines():
        label, shape, values = line.split("\t")
        layout, key = label.split(".", 1)
        pending.remove((layout, key))
        stage = key.split(".")[1].rstrip("0123456789")
        actual = list(map(float.fromhex, values.split()))
        if shape != str(len(X)) or len(actual) != len(X):
            raise ValueError(label)
        for i, (z, (t, scale)) in enumerate(zip(actual, targets[key])):
            cells += 1
            # Each public call screens its final scalar. The isolated
            # tie-breaking dot can round one ulp away. After cancellation
            # the full break_tie result must retain the exact residual.
            strict = (not t or abs(t) < sys.float_info.min or
                      (not key.startswith("routine.") and
                       key not in ("break_tie.projection0", "break_tie.product0")))
            exact += strict
            if not math.isfinite(z):
                raise ArithmeticError((host, label, i, z))
            err = abs(F(z)-t)
            if scale:
                worst[stage] = max(worst[stage], float(err/scale))
            ok = z == float(t) if strict else err <= delta*abs(t)
            if not ok:
                raise AssertionError((host, threads, label, i, z.hex(), float(t).hex()))
    if pending:
        raise ValueError(pending)
    print(host, threads, len(targets), cells, exact, *(f"{e:.6g}" for e in worst.values()), sep="\t")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        python_cases(Path(sys.argv[1]))
    else:
        threads = int(os.environ.get("XTX_THREADS", 1))
        if threads not in (1, 4):
            raise ValueError("Use XTX_THREADS=1 or 4")
        env = dict(os.environ, XTX_THREADS=str(threads), OMP_NUM_THREADS=str(threads),
                   OMP_DYNAMIC="FALSE", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        print("host\tthreads\tprobes\tcells\texact_checks\tmax_scaled_projection\tmax_scaled_product\tmax_scaled_sum")
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            targets = fixtures(Path(tmp))
            for host, cmd in (("R", ["Rscript", "--vanilla", Path(__file__).with_suffix(".R")]),
                              ("Python", [sys.executable, __file__])):
                out = subprocess.run([*cmd, tmp], env=env, text=True, stdout=subprocess.PIPE, check=True)
                check(host, threads, out.stdout, targets)
