"""Seeded signed-table differential check. Set XTX_THREADS=1 or 4."""

import os

threads = int(os.environ.get("XTX_THREADS", "1"))
if threads not in (1, 4):
    raise ValueError("XTX_THREADS must be 1 or 4")
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = str(threads)

import numpy as np
import XtX

XtX.options(threads=threads)


def products(X, Z, b, w):
    return dict(sx=X.T @ w, sz=Z.T @ w, fitted=Z.T @ (w * (X @ b)),
                xx=X.T @ (w[:, None] * X), zz=Z.T @ (w[:, None] * Z),
                xz=X.T @ (w[:, None] * Z), zx=Z.T @ (w[:, None] * X))


def build(group, ids, x, table):
    blocks = [dict(names=["one"]), dict(names=["x"], values=[x])]
    columns = [np.ones(len(x)), x]
    if table is not None:
        names = [f"f{i}" for i in range(table.shape[1])]
        blocks.extend([dict(names=names, codes=group, encoding=table),
                       dict(names=["x" + s for s in names], codes=group, encoding=table, values=[x])])
        F = table[ids]
        columns.extend([F, x[:, None] * F])
    return XtX.from_blocks(blocks, n=len(x)), np.column_stack(columns)


def check(step, A, B, b, w, ids, levels, case, cancel):
    # Dyadic data make the dense products exact. For the hard case use
    # just the surviving row as the oracle, never a cancelling BLAS sum.
    ref = w
    if cancel:
        w, ref = np.zeros_like(w), np.zeros_like(w)
        w[:3] = (2.**100, 1., -2.**100)
        ref[1] = 1.
    try:
        got = step(b=b, w=w)
    except Exception as exc:
        raise RuntimeError(f"{case} cancel={cancel}") from exc
    if ids is None:
        want = products(A, B, b, ref)
    else:
        parts = [products(A[t], B[t], b, ref[t]) for t in (ids == j for j in levels)]
        want = {name: np.stack([part[name] for part in parts]) for name in parts[0]}
        want["keys"] = levels
    assert got.keys() == want.keys(), case
    for name in want:
        np.testing.assert_array_equal(got[name], want[name], err_msg=f"{case} {name} cancel={cancel}")


seed = 73561
rng = np.random.default_rng(seed)
plan = XtX.design_compile(products, designs=("X", "Z"), rows="w")
checks = hard = 0
for trial in range(16):
    k = (4, 7, 11, 5, 9)[trial % 5]
    n = 16384 if trial in (0, 3) else 3 * k * k
    levels = np.arange(k)
    # Equal counts, independently shuffled membership and an optional empty level.
    f = np.arange(n) % (k - trial % 2)
    f[:3] = 1
    rng.shuffle(f[3:])
    h = f.copy()
    rng.shuffle(h[3:])
    x, z, w = rng.integers(-12, 13, size=(3, n)) / 4.
    x[:3], z[:3] = 1.5, -0.5
    g = XtX.design_groups(x[:, None], f, levels={"id": levels})
    q = XtX.design_groups(x[:, None], h, levels={"id": levels})
    I = np.eye(k)[:, 1:]
    E = rng.integers(-1, 2, size=(k, rng.integers(1, k + 2))).astype(float)
    if trial % 4 == 0:
        E = I * rng.choice([-1., 1.], size=(k, 1))
    elif trial % 4 == 1:
        E[0] = 0.
    elif trial % 4 == 2:
        E = I.copy()
        E[0] = -1.
    E[1, 0] = -1.
    if trial % 4 == 3 and E.shape[1] > 1:
        E[1, 1] = 1.
    X, A = build(g, f, x, E)
    b = rng.integers(-8, 9, size=A.shape[1]) / 8.
    R = rng.integers(-1, 2, size=(k, k // 2)).astype(float)
    # Identical support does not imply equal values. Reuse one cache
    # across opposite signs, widths, partners and fixed memberships.
    partners = dict(same=E.copy(), opposite=-E, indicator=I, random=R, numeric=None)
    for kind, table in partners.items():
        for shared, group, key in ((True, g, f), (False, q, h)):
            if not shared and table is None:
                continue
            Z, B = build(group, key, z, table)
            owner = XtX.design_own({"X": X, "Z": Z})
            for label, by, ids in (("all", None, None), ("g", g, f), ("h", q, h)):
                step = plan.bind(owner, by=by)
                case = f"seed={seed} trial={trial} {kind} shared={shared} by={label}"
                check(step, A, B, b, w, ids, levels, case, False)
                checks += 1
                if trial in (1, 2, 4, 7) and kind == "opposite":
                    check(step, A, B, b, w, ids, levels, case, True)
                    hard += 1

print(f"seed={seed} threads={threads} dense_checks={checks} cancellation_checks={hard}")
