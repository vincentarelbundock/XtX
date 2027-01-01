"""Run with a probe.py build. Each stderr label precedes its native counts."""

import os
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import XtX

XtX.options(threads=1)


def products(X, w):
    return dict(score=X.T @ w, gram=X.T @ (w[:, None] * X))


plan = XtX.design_compile(products, coefficients=None, rows="w")
n = 4096
i = (2039 * np.arange(n) + 37) % n
x = (5 * i + 1) % 17 - 8.
w = (17 * i + 3) % 13 - 6.
for k in (64, 256):
    # Balanced memberships. At 64 levels every f,h pair occurs once.
    f = i % k
    shuffled = (i + i // k + 1) % k
    g = XtX.design_groups(x[:, None], f)
    h = XtX.design_groups(x[:, None], shuffled)
    pos = np.arange(1, k)
    X = XtX.from_blocks([
        dict(names=["one"]), dict(names=["x"], values=[x]),
        dict(names=[f"f{j}" for j in pos], codes=g, positions=pos),
        dict(names=[f"xf{j}" for j in pos], codes=g, positions=pos, values=[x]),
    ], n=n)
    owner = XtX.design_own(X)
    outputs = ("score", "gram") if k == 64 else ("score",)
    for label, by, ids in (("g", g, f), ("h", h, shuffled)):
        step = plan.bind(owner, by=by)
        print(f"Python k={k} by={label} {','.join(outputs)}", file=sys.stderr, flush=True)
        got = step(w=w, outputs=outputs)
        assert list(got) == ["keys", *outputs]
        np.testing.assert_array_equal(got["keys"], np.arange(k))
        for j in range(k):
            take = ids == j
            F = f[take, None] == pos
            A = np.column_stack((np.ones(take.sum()), x[take], F, x[take, None] * F))
            W = w[take, None] * A
            np.testing.assert_array_equal(got["score"][j], W.sum(axis=0))
            if "gram" in outputs:
                np.testing.assert_array_equal(got["gram"][j], A.T @ W)
        grams = got["gram"].size if "gram" in outputs else 0
        print(f"Python n={n} p={X.shape[1]} k={k} by={label} checked score={got['score'].size} gram={grams} values")
