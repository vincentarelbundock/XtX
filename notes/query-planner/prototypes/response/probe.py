import time
from pathlib import Path
import numpy as np
import pandas as pd
import XtX
from XtX import _plan
from _frames import design_matrix

assert Path(XtX.__file__).resolve().is_relative_to(Path("python/src").resolve()), XtX.__file__
rng = np.random.default_rng(144)
print("rows,p,widths,squares,workers,weighted,aug_ms,sep_ms,direct_ms")
for n, p, widths in [
    (20003,32,(32,)), (20003,32,(1,31)), (20003,32,(16,16)), (20003,32,(64,)),
    (20003,32,(1,127)), (20003,32, (4,)*8), (1000,128,(128,)), (70003,128,(32,32))
]:
    d = design_matrix("~x*f", pd.DataFrame(dict(x=rng.normal(size=n),f=pd.Categorical(np.arange(n)%(p//2)))))
    ys = [np.asfortranarray(rng.normal(size=(n,q))) for q in widths]
    signed = rng.uniform(-0.5,1,n)
    for t in (1,4):
        XtX.options(threads=t)
        for weighted in (False,True):
            w = signed if weighted else None
            values = {-1:d,-2:w,**dict(enumerate(ys))}
            ids = [10,-1,-2 if weighted else _plan.NONE]
            for i in range(len(ys)):
                ids.extend((20+i,i,0))
            for k in sorted({1,len(ys)}):
                full = ids + [v for j in range(k) for v in (30+j,j,1)]
                def aug():
                    return _plan.gram(full,values.get)
                def sep():
                    r = _plan.gram(ids,values.get)
                    for j in range(k):
                        y = ys[j]
                        r[30+j] = y.T @ (w[:,None] * y if weighted else y)
                    return r
                def direct():
                    return _plan.gram(full,values.get,True)
                funcs = [aug,sep,direct]
                a,b,c = [f() for f in funcs]
                assert a.keys() == b.keys() == c.keys()
                for key in a:
                    for other in (b,c):
                        np.testing.assert_allclose(a[key],other[key],rtol=1e-10,atol=1e-9)
                    if key>=30:
                        np.testing.assert_array_equal(c[key],c[key].T)
                elapsed = np.empty((9,3))
                for r in range(len(elapsed)):
                    for i in np.roll(np.arange(3),r):
                        t0 = time.perf_counter_ns()
                        funcs[i]()
                        elapsed[r,i] = (time.perf_counter_ns()-t0)*1e-6
                print(n,p,"+".join(map(str,widths)),k,t,int(weighted),*np.median(elapsed,axis=0).round(4),sep=",",flush=True)
