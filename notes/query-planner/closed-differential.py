"""Run with the same arguments as closed-bench.py. Check pivoted, mixed
and unpivoted designs against the previous extension and a dense solve."""
import importlib.util
import sys

import numpy as np
import pandas as pd
import XtX
from _frames import design_matrix

spec = importlib.util.spec_from_file_location("baseline._core", sys.argv[1])
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
rng = np.random.default_rng(8932)
worst = 0.
count = 0
for n, levels in [(49, 4), (1021, 8), (4099, 17), (11001, 23)]:
    df = pd.DataFrame(dict(g=rng.integers(levels, size=n).astype(str), h=rng.choice(list("abc"), n),
                           x=rng.normal(size=n), y=rng.normal(size=n)))
    for f in ['0+g+g:x+g:y', 'g+h', '0+g:h+x', 'g*x+h*y', '0+g:x', 'x+y']:
        d = design_matrix('~ '+f, df)
        a = old.Design(n, d.p, [t.core() for t in d._structure.terms])
        b = d._core_design()
        X = np.asarray(d)
        p = d.p
        for permute in [False, True]:
            pivot = rng.permutation(p).astype(np.intc) if permute else None
            x = X[:, pivot] if permute else X
            block = np.linalg.cholesky(x.T@x+np.eye(p)).T
            diag = np.diag(rng.uniform(.5, 2., p)*rng.choice([-1., 1.], p))
            partial = block.copy()
            partial[0, -1] = -1.5
            sparse = diag + np.triu(rng.normal(size=(p,p))*(rng.random((p,p)) < 1/p), 1)
            for r in (block, partial, diag, sparse):
                u = np.asfortranarray(r)
                ref = np.linalg.solve(u.T, x.T)
                expected = (ref*ref).sum(axis=0)
                for t in [1, 4]:
                    before = old.factor_quad(a, u, pivot, t)
                    after = XtX._core.factor_quad(b, u, pivot, t)
                    np.testing.assert_allclose(after, before, rtol=1e-12, atol=1e-14)
                    np.testing.assert_allclose(after, expected, rtol=1e-12, atol=1e-14)
                    worst = max(worst, np.max(abs(after-before)/np.maximum(abs(before), np.finfo(float).tiny)))
                    count += 1
print(count, 'cases, max relative change', worst)
