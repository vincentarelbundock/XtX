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
    eta = X @ b
    m = expit(eta)
    w, u = m*(1-m), y-m
    def direct():
        return X @ b, X.T @ (w[:, None]*X), X.T @ u
    def block():
        with XtX.design_fuse() as z:
            z.output(eta=X @ b, G=X.T @ (w[:, None]*X), r=X.T @ u)
        return z["eta"], z["G"], z["r"]
    def full():
        m = expit(X @ b)
        return X.T @ ((m*(1-m))[:, None]*X), X.T @ (y-m)
    def fused():
        with XtX.design_fuse() as z:
            m = expit(X @ b)
            z.output(G=X.T @ ((m*(1-m))[:, None]*X), r=X.T @ (y-m))
        return z["G"], z["r"]
    def host():
        m = expit(eta)
        return m*(1-m), y-m
    funcs = [full, fused, direct, block, host, lambda: X.T @ (w[:, None]*X), lambda: X @ b, lambda: X.T @ u]
    z = [f() for f in funcs]
    for j in (0,2):
        for a,c in zip(z[j],z[j+1],strict=True):
            np.testing.assert_allclose(a,c,atol=1e-9,rtol=1e-10)
    ms = np.empty((9,len(funcs)))
    for i in range(9):
        for j in range(len(funcs)) if i%2 else reversed(range(len(funcs))):
            f = funcs[j]
            start = perf_counter()
            f()
            ms[i,j] = 1000*(perf_counter()-start)
    print(tag,*np.median(ms,axis=0),np.max(abs(z[5]-z[5].T)),flush=True)
