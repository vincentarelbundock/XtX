"""Run with a probe.py build. Each stderr label precedes its native counts."""

import os
import sys

workers = int(os.environ.get("XTX_THREADS", "1"))
if workers not in (1, 4):
    raise ValueError("XTX_THREADS must be 1 or 4")
for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = str(workers)

import numpy as np
import pandas as pd
from formulaic import model_matrix
import XtX

XtX.options(threads=workers)


def products(X, w):
    return dict(score=X.T @ w, gram=X.T @ (w[:, None] * X))


def blocks(x, g, main, slope=None):
    pos = range(1, g.G)
    return XtX.from_blocks([
        dict(names=["one"]), dict(names=["x"], values=[x]),
        dict(names=[f"f{j}" for j in pos], codes=g, **main),
        dict(names=[f"xf{j}" for j in pos], codes=g, values=[x], **(main if slope is None else slope)),
    ], n=len(x))


def check_routes(X, x, f, g, w):
    k = g.G
    frame = pd.DataFrame(dict(x=x, f=pd.Categorical(f, categories=np.arange(k))))
    # Independent row definitions. All products and sums are small integers.
    treatment = f[:, None] == np.arange(1, k)
    effect = (f[:, None] == np.arange(k - 1)).astype(float)
    effect[f == k - 1] = -1
    signed = dict(encoding=np.vstack((np.eye(k - 1), -np.ones(k - 1))))
    for mode in ("treatment", "sum", "mixed"):
        main = effect if mode == "sum" else treatment
        slope = treatment if mode == "treatment" else effect
        A = np.column_stack((np.ones(len(x)), x, main, x[:, None] * slope))
        ref = A.T @ (w[:, None] * A)
        # In the mixed case the slope uses different contrasts on the same codes.
        direct = X
        if mode != "treatment":
            main_map = signed if mode == "sum" else dict(positions=range(1, k))
            direct = blocks(x, g, main_map, signed)
        designs = dict(blocks=direct)
        if mode != "mixed":
            spec = "~ x * f" if mode == "treatment" else "~ x * C(f, contr.sum)"
            designs["formula"] = model_matrix(spec, frame, materializer=XtX.FormulaicMaterializer)
        for origin, D in designs.items():
            np.testing.assert_array_equal(np.asarray(D), A)
            step = plan.bind(D)
            label = f"Python k={k} by=none threads={workers} {origin} {mode}"
            print(label, "ordinary gram", file=sys.stderr, flush=True)
            np.testing.assert_array_equal(D.T @ (w[:, None] * D), ref)
            print(label, "prepared gram", file=sys.stderr, flush=True)
            got = step(w=w, outputs="gram")
            assert list(got) == ["gram"]
            np.testing.assert_array_equal(got["gram"], ref)
            print(label, "checked ordinary and prepared gram against dense oracle")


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
    X = blocks(x, g, dict(positions=pos))
    if k == 64:
        check_routes(X, x, f, g, w)
    owner = XtX.design_own(X)
    outputs = ("score", "gram") if k == 64 else ("score",)
    for label, by, ids in (("g", g, f), ("h", h, shuffled)):
        step = plan.bind(owner, by=by)
        print(f"Python k={k} by={label} {','.join(outputs)} threads={workers} blocks treatment prepared",
              file=sys.stderr, flush=True)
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
