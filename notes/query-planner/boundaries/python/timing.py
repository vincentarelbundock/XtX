"""Boundary costs and the counterfactual of mandatory copies."""
import sys,time,tracemalloc

import numpy as np
import XtX

rng=np.random.default_rng(51)

XtX.options(threads=1)
for n,p in [(128,8),(32768,32)]:
    a=rng.normal(size=(n,p))
    y=rng.normal(size=n)
    d=XtX.from_array(a)

    def block(mode):
        with XtX.design_fuse() as f:
            if mode in ('borrow','copy'):
                x=f.input(a.copy() if mode=='copy' else a)
                f.output(z=x.T@y)
            elif mode=='barrier':
                score=d.T@y
                z=f.compute(score)
                f.output(score=score, twice=score*2)
            elif mode=='project':
                f.output(sq=np.diag(d.T@d), g=d.T@y)
            elif mode=='trace':
                x=f.input(a)
                f.output(z=np.trace(x.T@x))
            elif mode=='stack':
                x=f.input(y)
                f.output(z=np.stack([x,x]))
            elif mode=='capture':
                x=f.input(y)
                for j in range(120):
                    x=x+1
        return f

    cases='borrow copy barrier project trace stack capture'.split()
    for k in cases:
        block(k)
    for line in sys.stdin:
        k=line.strip()
        if k == "next":
            print(1,flush=True)
            break
        if k.startswith("peak "):
            tracemalloc.start()
            block(k[5:])
            peak=tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
            print(peak/1024,flush=True)
        else:
            start=time.perf_counter_ns()
            for _ in range(24):
                block(k)
            print((time.perf_counter_ns()-start)/24000,flush=True)
