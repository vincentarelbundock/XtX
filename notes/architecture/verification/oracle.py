"""Shared local arithmetic fixtures for #43, independent of either XtX binding.

From the worktree root, set R_LIBS and PYTHONPATH to the builds under test.
ulimit -c 0
XTX_THREADS=1 python/.venv/bin/python notes/architecture/verification/oracle.py
Repeat with XTX_THREADS=4. Neither host needs extra long-double precision.
"""
from decimal import Decimal, localcontext
from fractions import Fraction as F
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

TOP = sys.float_info.max
Q = 2.**-1074
H = 2.**-27
BIG = 2.**600
RATIONAL = np.vectorize(lambda x: F(float(x)), otypes=[object])


def fixtures(directory):
    # One group per stress family. A common factor level contains the
    # entire cancellation, and both factor levels occur among routine rows.
    rows, labels = [], []

    def group(name, w, x=1., z=1., level=1, u=None):
        labels.append(name)
        rows.extend(zip(*np.broadcast_arrays(len(labels), level, x, z, w if u is None else u, w)))

    group("unit16", [1e16, 1, -1e16])
    group("unit20", [1e20, 1, -1e20], level=2)
    group("nested", [2.**70, 2.**140, 1, -2.**140, -2.**70])
    group("max", [TOP, TOP, -TOP])
    group("negative-max", [-TOP, -TOP, TOP])
    group("residual", [1-H, -1], [1+H, 1])
    group("triple", [3, -3], [1+H, 1], [1-H, 1], 2)
    group("small-weight", [1/BIG], 2.**150, 2.**150)
    group("large-weight", [-BIG], 2.**-150, 2.**-150, 2)
    group("half-even-down", [Q], .5)
    group("half-even-up", [-Q], 1.5)
    group("two-halves", [Q, Q], .5, level=2)
    group("zero-weight", [0.], 2.**150, -2.**150)
    i = np.arange(37)
    group("routine", (i % 7 - 3) / 3, (i % 9 - 4) / 7, (i % 5 - 2) / 9,
          i % 2 + 1, (i % 11 - 5) / 5)
    data = np.array(rows, dtype="<f8")
    data.tofile(directory / "data")
    # Padding spreads the same nonzero contributions over worker chunks.
    # Interleave the groups so the opposite endpoints land far apart.
    padded = np.zeros((131075, 6), dtype="<f8")
    padded[:, :2] = 1
    order = np.argsort(np.arange(len(data)) % 3, kind="stable")
    padded[np.linspace(0, len(padded)-1, len(data), dtype=int)] = data[order]
    padded.tofile(directory / "spread")
    overflow = np.array([[2, 1, 1, 0, TOP], [0, 2.**970, 2.**969, 0, 1],
                         [0, 0, 0, 1+H, 1-H], [0, 0, 0, 1, -1]], dtype="<f8")
    overflow.tofile(directory / "overflow")
    # Mapped terms require magnitudes in [1e-50, 1e50], dense inputs
    # in [1e-100, 1e100], apart from zeros. Dynamic weights can be wider.
    # Exercise larger and smaller entries in ordinary algebra separately.
    extreme = np.array([[BIG, BIG, 1/BIG], [1/BIG, 1/BIG, -BIG], [BIG, -BIG, 0.],
                        [.25, 2., TOP], [BIG, .5, Q]], dtype="<f8")
    extreme.tofile(directory / "extreme")
    eta = np.array([-740, -700, -40, 40, 700, 740], dtype="<f8")
    eta.tofile(directory / "eta")
    return data, labels, overflow, extreme, eta


def references(data, overflow, extreme, eta):
    k, f, x, z, u, w = RATIONAL(data).T
    a, b = (f == 1).astype(int), (f == 2).astype(int)
    X = np.column_stack((a, b, x, a*x, b*x))
    Z = np.column_stack((np.ones(len(z), dtype=int), z))
    groups = [k == j for j in sorted(set(k))]

    def products(A, B, v, t):
        return dict(score=A.T @ v, gram=A.T @ (t[:, None] * A), rect=A.T @ (t[:, None] * B))

    def sums(values):
        return np.stack([values[take].sum(axis=0) for take in groups])

    joint = products(X, Z, u, w)
    parts = [products(X[m], Z[m], u[m], w[m]) for m in groups]
    grouped = {key: np.stack([part[key] for part in parts]) for key in joint}
    selected = [2, 0, 2, 2]
    # A completed row scale rounds once. A weight in a contraction does not.
    scaled = RATIONAL(X * w[:, None])
    ordinary = dict(**joint, prediction=X @ [2**60, 2**60, 1, -2**60, -2**60],
                    residual=X @ [-1, -1, F(1-H), 0, 0],
                    selected=X[:, selected] @ [2**60, 1, 0, -2**60],
                    quadratic=(a-b)*x/2 + x*x*F(2)**-603,
                    diagonal=np.diag(joint["gram"]), weighted=sums(X * w[:, None]),
                    scaled=sums(scaled), twice=sums(RATIONAL(scaled * z[:, None])),
                    selected_gram=grouped["gram"][:, selected][:, :, selected])
    targets = {}
    for layout in ("dense", "mapped"):
        for route, values in (("ordinary", ordinary), ("prepared", joint),
                              ("grouped", grouped), ("spread", grouped)):
            for name, value in values.items():
                targets[f"{layout}.{route}.{name}"] = value
    block = RATIONAL(overflow)
    targets["overflow"] = block[:, :-1].T @ block[:, -1]
    targets["negative"] = -targets["overflow"]
    left, right, weight = RATIONAL(extreme).T
    targets["extreme_rect"] = np.diag(left * right * weight)
    targets["extreme_gram"] = np.diag(left * left * weight)
    # The logistic check is a separate function-value test, as in test_prepared.py.
    with localcontext() as ctx:
        ctx.prec = 100
        tail = [Decimal(-abs(int(t))).exp() for t in eta]
        targets["curvature"] = np.array([F(t / (1+t)**2) for t in tail], dtype=object)
    return targets


def check(label, text, targets, families, threads):
    seen = set()
    worst, cells, exact = F(0), 0, 0
    for line in text.splitlines():
        name, shape, values = line.split("\t")
        ref = targets[name]
        if name in seen or tuple(map(int, shape.split(","))) != ref.shape:
            raise ValueError(f"{label} duplicate or incorrectly shaped result {name} {shape}")
        seen.add(name)
        got = np.array([float.fromhex(v) for v in values.split()]).reshape(ref.shape, order="F")
        if name.endswith("gram") and not np.array_equal(got, got.swapaxes(-1, -2)):
            raise AssertionError(f"{label} asymmetric {name}")
        for index in np.ndindex(ref.shape):
            t, actual = F(ref[index]), float(got[index])
            cells += 1
            # Halfway subnormals use ties to even. At the top boundary a
            # half ulp above MAX rounds to infinity. Compare before rounding
            # for ordinary normals, with no absolute tolerance near zero.
            if abs(t) < sys.float_info.min or abs(t) >= TOP or abs(t) in (1, F(H*H), F(3*H*H)):
                exact += 1
                try:
                    ok = actual == float(t)
                except OverflowError:
                    ok = actual == (math.inf if t > 0 else -math.inf)
            elif math.isfinite(actual):
                error = abs((F(actual) - t) / t)
                worst = max(worst, error)
                ok = error <= (F(4, 10**15) if name == "curvature" else F(1, 2**26))
            else:
                ok = False
            if not ok:
                family = families[index[0]] if ref.shape[0] == len(families) else ""
                raise AssertionError(f"{label} {threads} {name}{index} {family}: {actual.hex()} vs {t}")
    if seen != targets.keys():
        raise ValueError(f"Missing outputs {targets.keys() - seen}")
    print(f"{label}\t{threads}\t{len(families)}\t{cells}\t{exact}\t{float(worst):.6g}", flush=True)


if __name__ == "__main__":
    threads = int(os.environ.get("XTX_THREADS", 1))
    if threads not in (1, 4):
        raise ValueError("Use XTX_THREADS=1 or 4")
    env = dict(os.environ, XTX_THREADS=str(threads), OMP_NUM_THREADS=str(threads),
               OMP_DYNAMIC="FALSE", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    print("host\tthreads\tfamilies\tcells\texact_checks\tmax_relative_error", flush=True)
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
        data, families, overflow, extreme, eta = fixtures(Path(tmp))
        targets = references(data, overflow, extreme, eta)
        for label, command in (("R", ["Rscript", "--vanilla", "cases.R"]),
                               ("Python", [sys.executable, "cases.py"])):
            command[-1] = str(Path(__file__).with_name(command[-1]))
            out = subprocess.run([*command, tmp], env=env, text=True, stdout=subprocess.PIPE, check=True)
            check(label, out.stdout, targets, families, threads)
