"""Shared column-major input and independent design expansion for both hosts."""
from pathlib import Path
import hashlib
import numpy as np


def generate(folder, n, p, layout, seed, groups, signed=False, skew=False):
    rng = np.random.default_rng(seed)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()

    def write(name, v):
        a = np.asarray(v).ravel(order="F")
        digest.update(memoryview(a).cast("B"))
        a.tofile(folder / name)

    x = rng.normal(size=n)
    b = rng.integers(2, size=n, dtype=np.int32)
    levels = p // 2 if layout == "interaction" else p - 2
    f = rng.permutation(np.arange(n, dtype=np.int32) % levels)
    g = rng.permutation(np.arange(n, dtype=np.int32) % groups)
    if skew:
        f[levels:] = np.minimum(rng.zipf(1.8, n-levels)-1, levels-1)
        f[:levels] = np.arange(levels)
        g[groups:] = np.minimum(rng.zipf(2., n-groups)-1, groups-1)
        g[:groups] = np.arange(groups)
    w = rng.uniform(.1, 1.1, n)
    if signed:
        w[::2] *= -1
        w[::7] = 0
    Y = rng.normal(size=(8, n)).T
    for k, v in dict(x=x, b=b, f=f, g=g, w=w, Y=Y).items():
        write(k, v)
    keep = np.arange(p) if n <= 100000 else np.unique(np.linspace(0, p - 1, 12, dtype=int))
    if layout == "continuous":
        X = rng.normal(size=(p, n)).T
        write("X", X)
        A = X[:, keep]
    else:
        def col(i):
            if i == 0:
                return np.ones(n)
            if i == 1:
                return x
            if layout == "mixed":
                return b if i == 2 else (f == i - 2)
            return f == i-1 if i <= levels else x * (f == i-levels)
        A = np.column_stack([col(i) for i in keep])
    by = np.column_stack([np.bincount(g, a, minlength=groups) for a in A.T])
    write("keep", keep.astype(np.int32))
    write("gram", A.T @ (w[:, None]*A))
    write("rhs", A.T @ Y)
    write("group", by)
    return digest.hexdigest()
