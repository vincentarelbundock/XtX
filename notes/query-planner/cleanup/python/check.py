"""Compare original and candidate outputs, including fallback and warnings."""
import warnings
from formulaic import model_matrix
import numpy as np
import pandas as pd
import XtX
from XtX._design import quadratic_diagonal

for workers in (1,4):
    XtX.options(threads=workers)
    data = pd.DataFrame(dict(x=np.arange(24.),g=pd.Categorical(np.arange(24)%4)))
    d = model_matrix("~ x * g", data, materializer=XtX.FormulaicMaterializer).__wrapped__
    for x in (d,d * 2.):
        for column in (True,False):
            for val in (0.,np.nan,np.inf,1e-250,1e250):
                for which in ("V","b"):
                    b = np.arange(d.p,dtype=float)
                    v = np.eye(d.p)
                    if which == "V":
                        v[1,2] = val
                    else:
                        b[1] = val
                    if column:
                        b = b[:,None]
                    with warnings.catch_warnings(record=True) as log:
                        warnings.simplefilter("always")
                        with XtX.design_fuse() as f:
                            out = [x @ b,quadratic_diagonal(x,v)]
                            assert "predict" in dict(f._plan(f._state(out))[1])
                            try:
                                p,q = f.compute(out)
                            except ValueError as e:
                                assert not np.isfinite(val)
                                print(str(e), [(w.category.__name__, str(w.message)) for w in log])
                                continue
                        assert not np.shares_memory(p,q)
                        assert p.shape == ((24,1) if column else (24,))
                        assert q.shape == (24,)
                        print(p.tolist(),q.tolist(),[(e.category.__name__,str(e.message)) for e in log])
