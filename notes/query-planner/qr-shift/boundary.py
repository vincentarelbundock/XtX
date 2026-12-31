"""Exact coefficients and known full rank at the former boundary."""
import resource, sys, time, warnings
import numpy as np
import pandas as pd
import XtX
from _frames import design_matrix

mode, width = sys.argv[1:]
p = int(width)
L = p//2
XtX.options(threads=4)
n = 6*L
g = np.repeat(np.arange(L),6)
x = 1024.+np.tile([-1.,-1.,0.,0.,1.,1.],L)
b = np.tile([False,True],n//2)
d = pd.DataFrame(dict(x=x,b=b,f=pd.Categorical(g)))
D = design_matrix("~ f + f:x" + (" + b" if p%2 else ""),d)
coef = np.arange(p)%5-2.
y = D@coef
with warnings.catch_warnings(record=True) as w:
    start = time.perf_counter()
    q = XtX.qr(D)
    beta = q.coef(y)
    seconds = time.perf_counter()-start
    err = np.max(abs(beta-coef))
    residual = np.max(abs(q.resid(y)))
print(mode,p,n,q.rank,np.array_equal(q.pivot,np.arange(p)),q._centered is not None,
      len(w),seconds,err,residual,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,sep=",",flush=True)
