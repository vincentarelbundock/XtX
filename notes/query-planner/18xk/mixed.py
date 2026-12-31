import csv, time, sys
from statistics import median
import numpy as np
import pandas as pd
from formulaic import model_matrix
from scipy.special import expit
import XtX

def run(mode):
    with XtX.design_fuse() as out:
        a = out.input(x) if mode=='ordinary' else d
        mu = expit(a@b)
        w = mu*(1-mu)
        out.output(m=mu,g=a.T@(y-mu),h=a.crossprod(weights=w) if mode=='explicit' else a.T@(w[:,None]*a))
    return out['m'],out['g'],out['h']

rng = np.random.default_rng(18)
write = csv.writer(sys.stdout,lineterminator='\n').writerow
write('n p kind threads method ms'.split())
for n in (503,40000):
    data = pd.DataFrame(dict(x=rng.normal(size=n),i=rng.integers(1,7,n),flag=np.arange(n)%2==0,f=pd.Categorical(np.arange(n)%19)))
    y = data.flag.to_numpy(dtype=float)
    for kind,expr in [('numeric','x+i+flag'),('interaction','x*f+i+flag')]:
        d = model_matrix(expr,data,materializer=XtX.FormulaicMaterializer)
        x = d.to_numpy()
        b = rng.normal(size=x.shape[1])/np.sqrt(x.shape[1])
        m = expit(x@b)
        ref = m,x.T@(y-m),x.T@((m*(1-m))[:,None]*x)
        for t in (1,4):
            XtX.options(threads=t)
            times = dict(ordinary=[],structured=[],explicit=[])
            for mode in times:
                for u,v in zip(ref,run(mode)):
                    np.testing.assert_allclose(u,v,atol=1e-8,rtol=1e-9)
            for _ in range(7):
                for mode in rng.permutation(list(times)):
                    start = time.perf_counter_ns()
                    run(mode)
                    times[mode].append((time.perf_counter_ns()-start)/1e6)
            for mode in times:
                write([n,x.shape[1],kind,t,mode,median(times[mode])])
