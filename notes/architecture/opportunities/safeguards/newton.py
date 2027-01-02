"""Check score-screen decisions along the weighted Newton fixture via newton.sh."""
import ctypes
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path("notes/architecture/study").resolve()))
import fit
import numpy as np
from formulaic import model_matrix
import XtX


data, y, a, offset = fit.inputs()
formula = "~ x + f" if fit.args.factors == 1 else "~ x + f + g"
X = model_matrix(formula, data, materializer=XtX.FormulaicMaterializer)
evaluate = fit.evaluator(X, y, a, offset)
trace, _, _ = fit.newton(evaluate, X.shape[1], a.sum())
active = (a != 0).astype(float)
x = data.x.to_numpy()
codes = [data[col].cat.codes.to_numpy() for col in data.columns[1:]]


decide = ctypes.CDLL(os.environ["DECISION"]).decision
decide.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
indices = [np.flatnonzero(c == level) for c in codes for level in range(1, c.max() + 1)]
x = np.ascontiguousarray(x)
if fit.args.factors == 1:
    print("factors", "call", "kind", "width", "intercept", "numeric", "indicators", sep="\t")
for i, (kind, b, z) in enumerate(trace):
    eta = ((X @ b) + offset) * active
    neg = eta < 0.
    t = np.exp(-np.abs(eta))
    u = a * ((1. - neg) - y * active - (1. - 2. * neg) * (t * (1. / (1. + t))))
    score = z["gradient"]
    assert len(indices) + 2 == len(score)
    np.testing.assert_allclose(X.T @ u, score, atol=1e-9, rtol=1e-10)
    assert u.flags.c_contiguous
    hits = 0
    for idx in indices:
        terms = u[idx]
        hits += decide(terms.ctypes.data, None, len(terms))
    print(fit.args.factors, i, kind, len(score), decide(u.ctypes.data, None, len(u)),
          decide(u.ctypes.data, x.ctypes.data, len(u)), hits, sep="\t")
