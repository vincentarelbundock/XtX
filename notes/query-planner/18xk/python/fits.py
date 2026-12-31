"""Randomized paired full logistic fits. Run with OPENBLAS_NUM_THREADS=1."""
import csv, sys, time
from statistics import median
import numpy as np
from scipy.special import expit
import XtX

rng = np.random.default_rng(18)

def fit(mode):
    b = np.zeros(p)
    for step in range(20):
        if mode == 'eager':
            m = expit(x@b)
            w = m*(1-m)
            g = x.T@(y-m)
            h = x.T@(w[:,None]*x)
        else:
            with XtX.design_fuse() as f:
                a = f.input(x) if mode == 'plain' else d
                m = expit(a@b)
                w = m*(1-m)
                f.output(mu=m,g=a.T@(y-m),h=a.T@(w[:,None]*a))
            m,g,h = f['mu'], f['g'], f['h']
        delta = np.linalg.solve(h,g)
        b += delta
        if np.max(np.abs(delta)) < 1e-8:
            return step+1,b,expit(x@b)
    raise ValueError("fit did not converge")

write=csv.writer(sys.stdout,lineterminator='\n').writerow
write("n p order threads steps eager_ms plain_ms design_ms".split())
modes=['eager','plain','design']
for n,p in ((1000,8),(100000,8),(20000,32),(20000,128),(4000,512)):
    z=rng.normal(size=(n,p))
    y=rng.integers(0,2,n).astype(float)
    for order in 'CF':
        x=np.array(z,order=order)
        d=XtX.from_array(x)
        for threads in (1,4):
            XtX.options(threads=threads)
            ref=fit('eager')
            times={k:[] for k in modes}
            for j in range(6):
                for k in rng.permutation(modes):
                    start=time.perf_counter_ns()
                    out=fit(k)
                    dt=(time.perf_counter_ns()-start)/1e6
                    assert ref[0]==out[0]
                    for u,v in zip(ref[1:],out[1:]):
                        np.testing.assert_allclose(u,v,rtol=1e-8,atol=1e-10)
                    if j: times[k].append(dt)
            write([n,p,order,threads,ref[0],*[round(median(times[k]),4) for k in modes]])
            sys.stdout.flush()
