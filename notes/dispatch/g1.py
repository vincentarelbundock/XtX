import os
import numpy as np
import pandas as pd
from scipy.special import expit
from formulaic import model_matrix
import XtX
from time import perf_counter
t = int(os.environ["OMP_NUM_THREADS"])
XtX.options(threads=t)
print(XtX.__file__, t)
rng = np.random.default_rng(33)
for tag in ["f","fg","128","512","10"]:
    n = {"128":20000,"512":4000}.get(tag,200000)
    if tag.startswith("f"):
        d = pd.DataFrame(dict(x=rng.normal(size=n), f=pd.Categorical(rng.integers(100,size=n)),
                              g=pd.Categorical(rng.integers(30,size=n))))
        X = model_matrix("~ x+f" + ("+g" if tag=="fg" else ""),d,materializer=XtX.FormulaicMaterializer)
    else:
        X = XtX.from_array(rng.normal(size=(n,int(tag))))
    b = rng.normal(size=X.shape[1])/30
    y = rng.integers(2,size=n).astype(float)
    def direct():
        m = expit(X @ b)
        return X.crossprod(weights=m*(1-m)), X.T @ (y-m)
    def block():
        with XtX.design_fuse() as z:
            m = expit(X @ b)
            z.output(G=X.crossprod(weights=m*(1-m)), r=X.T @ (y-m))
        return z["G"],z["r"]
    for a,c in zip(direct(),block(),strict=True):
        np.testing.assert_allclose(a,c,atol=1e-9,rtol=1e-10)
    ms = np.empty((9,2))
    for i in range(9):
        for j in (0,1) if i%2 else (1,0):
            f = (direct,block)[j]
            start = perf_counter()
            f()
            ms[i,j] = 1000*(perf_counter()-start)
    print(tag,*np.median(ms,axis=0))
