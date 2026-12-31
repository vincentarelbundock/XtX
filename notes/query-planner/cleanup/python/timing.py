"""Audit the duplicate operand scans for paired structured predictions."""
import sys, time, tracemalloc, os
import numpy as np
import pandas as pd
from formulaic import model_matrix
import XtX
from XtX._design import quadratic_diagonal

rng = np.random.default_rng(79)
assert str(XtX.__file__).startswith(os.environ["PYTHONPATH"].split(":")[0])
layout = "layout" in sys.argv
for workers in [1, 4]:
    XtX.options(threads=workers)
    for n, p in ([(128,8),(32768,8),(16384,64)] if layout else [(128, 8), (32768, 256)]):
        data = pd.DataFrame({"g":pd.Categorical(np.arange(n)%p)})
        d = model_matrix("~ 0 + g", data, materializer=XtX.FormulaicMaterializer).__wrapped__
        assert d.structured and d.p == p
        b, v = rng.normal(size=p), rng.normal(size=(p,p))
        if layout:
            a = rng.normal(size=(n,p))
            d = XtX._design.Design(dense=a)
            assert not d._dense.flags.f_contiguous
        def block(k):
            if k == "array":
                return quadratic_diagonal(a,v)
            with XtX.design_fuse() as f:
                out = [d @ b, quadratic_diagonal(d,v)]
                if k == "plan":
                    return f._plan(f._state(out))
                return f.compute(out)
        assert "predict" in dict(block("plan")[1])
        pred, diag = block("total")
        np.testing.assert_allclose(pred, a @ b if layout else np.resize(b,n), atol=1e-10)
        np.testing.assert_allclose(diag, ((a @ v)*a).sum(1) if layout else np.resize(v.diagonal(),n), atol=1e-10)
        if layout:
            np.testing.assert_allclose(block("array"), ((a @ v)*a).sum(1), atol=1e-10)
        reps = 2 if layout else 10
        for line in sys.stdin:
            k = line.strip()
            if k == "next":
                print(1,flush=True)
                break
            if k.startswith("peak "):
                tracemalloc.start()
                block(k[5:])
                peak = tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
                print(peak/1024,flush=True)
            else:
                start = time.perf_counter_ns()
                for _ in range(reps):
                    block(k)
                print((time.perf_counter_ns()-start)/(reps*1000),flush=True)
