"""Ablate only x86 runtime dispatch and grouped four-column scheduling."""
import gc, os
assert os.sched_getaffinity(0)=={4}
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter_ns
from statistics import median
import numpy as np
import XtX

variant = sys.argv[1]
assert Path(XtX._core.__file__).resolve().is_relative_to(Path(variant).resolve())
XtX.options(threads=1)
gc.disable()
rng = np.random.default_rng(734)
def measure(case, n, p, g, fn, repeats=7):
    out = np.asarray(fn())
    digest = sha256(out.tobytes()).hexdigest()
    print("ready",flush=True)
    for _ in range(2):
        order=input()
        raw=[]
        fn()
        for _ in range(repeats):
            start = perf_counter_ns()
            fn()
            raw.append((perf_counter_ns()-start)/1000.)
        print(variant,order,case,n,p,g,round(median(raw),2),digest,sep='\t',flush=True)

for n,p,G in [(257,3,5),(8191,4,2),(8191,5,5),(8191,19,127),(8191,64,500),
              (20000,128,500),(24000,17,4000),(16381,9,12000),(32768,16,1),(32768,16,32768),(131071,4,131071),(65535,5,15000)]:
    A = np.asfortranarray(rng.normal(size=(n,p)))
    X = XtX.from_array(A)
    g = XtX.design_groups(X, rng.permutation(n)%G)
    w = rng.normal(size=n)
    measure("sum",n,p,G, lambda: XtX.design_statistic(X, by=g).values)
    measure("weighted",n,p,G,lambda: XtX.design_statistic(X, by=g,weights=w).values)
    if G in (5,127,500):
        b = rng.normal(size=p)
        measure("predict",n,p,G,lambda: X @ b)
        measure("score",n,p,G,lambda: X.T @ w)

for n,p in [(4000,10),(20000,100)]:
    f=rng.integers(p,size=n)
    x = rng.normal(size=n)
    D=XtX.from_blocks([dict(names=["1"]),dict(names=["x"],values=[x]),
        dict(names=[f'f{i}' for i in range(p-1)],codes=f,positions=list(range(1,p))),
        dict(names=[f'x:f{i}' for i in range(p-1)],codes=f,positions=list(range(1,p)),values=[x])],n=n)
    w=rng.normal(size=n)
    b=rng.normal(size=D.p)
    measure("mapped_predict",n,p,0,lambda: D @ b)
    measure("mapped_score",n,p,0,lambda: D.T @ w)
    measure("mapped_gram",n,p,0,lambda: D.crossprod(weights=w))

d=2.**-27
for p in (4,5,19):
    scale=np.exp2(np.arange(p)-p//2)
    X=XtX.from_array(np.asfortranarray(np.outer([1+d,-1.,-1.,1+d],scale)))
    g=XtX.design_groups(X,[0,1,0,1])
    w=np.array([1-d,1.,1.,1-d])
    np.testing.assert_array_equal(XtX.design_statistic(X,by=g,weights=w).values,np.tile(-d*d*scale,(2,1)))
    w[0]=np.inf
    got=XtX.design_statistic(X,by=g,weights=w).values
    assert np.isposinf(got[0]).all()
    np.testing.assert_array_equal(got[1],-d*d*scale)
