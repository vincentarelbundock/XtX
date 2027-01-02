"""Check the bounds of ARITHMETIC.md against exact rational sums: python check_bounds.py [seeds]"""
import sys
from fractions import Fraction as F
import numpy as np, pandas as pd, XtX
from formulaic import model_matrix

U = 2.**-53
worst = {}

failures = []

def note(kind, got, terms, product, second, n):
    """|got - sum(terms)| against (roundings of the class) u sum|terms| and a second-order term. The latter is
    far below the worst case in ARITHMETIC.md, to see more."""
    t, M = sum(terms, F(0)), sum(map(abs, terms), F(0))
    err = abs(F(float(got)) - t)
    bound = F(U) * abs(t) + F(product * U) * M + F(second) + F(2.**-1074) * (len(terms) + 1)
    ratio = float(err / bound) if bound else (0. if not err else np.inf)
    worst[kind] = max(worst.get(kind, 0.), ratio)
    # The worst case of the contract decides. The ratio above shows how close typical errors come.
    limit = bound + 4 * n**3 * F(second) / n**2
    if err > limit: failures.append((kind, float(err), float(limit)))

def main(seeds):
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        XtX.options(threads=int(rng.choice([1, 4])))
        n = int(rng.choice([7, 300, 1100, 2600, 20000], p=[.3, .3, .2, .15, .05]))
        size = 10.**rng.integers(-8, 9, 3)
        x, z = size[0] * rng.normal(size=n), size[1] * rng.normal(size=n)
        if seed % 2:   # sums that cancel
            h = n // 2
            x[h:2*h], z[h:2*h] = x[:h], z[:h]
        f = rng.integers(0, 4, n)
        if seed % 2: f[h:2*h] = f[:h]
        if seed % 3 == 0: f = np.sort(f)
        w = size[2] * rng.normal(size=n)
        if seed % 2: w[h:2*h] = -w[:h] * (1 + 2.**-40 * rng.integers(-2, 3, h))
        d = pd.DataFrame(dict(x=x, z=z, f=pd.Categorical(f, categories=range(4))))
        m = model_matrix("~ x + z + f", d, materializer=XtX.FormulaicMaterializer)
        D = getattr(m, "__wrapped__", m)
        A = np.asarray(D)
        ex = [[F(float(v)) for v in c] for c in A.T]
        W = [F(float(v)) for v in w]
        numeric = {1, 2}
        score, gram = D.T @ w, D.crossprod(weights=w)
        g = XtX.design_groups(D, f)
        by = np.asarray(XtX.design_statistic(D, "sum", by=g, weights=w))
        labels = np.unique(f)
        for i in range(A.shape[1]):
            T = [a * b for a, b in zip(ex[i], W)]
            second = (n * U)**2 * float(max(map(abs, T))) * 4
            note("score, numeric" if i in numeric else "score, sum or level", score[i], T, 90 if i in numeric else 0, second, n)
            for k, l in enumerate(labels):
                note("sum by group", by[k, i], [t for t, c in zip(T, f) if c == l], 1, second, n)
            for j in range(i, A.shape[1]):
                T2 = [a * b for a, b in zip(T, ex[j])]
                second = (n * U)**2 * float(max(map(abs, T2))) * 4
                both = not {i, j} & {3, 4, 5}
                note("gram, numeric block" if both else "gram, level by numeric" if {i, j} & numeric else "gram, levels", gram[i, j], T2,
                     520 if both else 2 if {i, j} & numeric else 0, second, n)
    for k, v in worst.items(): print(f"{k:26s} largest error / bound {v:.3f}")
    for f in failures: print("ABOVE THE BOUND", *f)
    return bool(failures)

sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 40))
