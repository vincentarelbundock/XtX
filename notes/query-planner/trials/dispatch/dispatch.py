import csv, itertools, sys, time
import numpy as np
import pandas as pd
import XtX
from XtX import _ops
from XtX._design import quadratic_diagonal
from _frames import design_matrix
import os
explicit = os.getenv("EXPLICIT") == "1"
if explicit:
    from XtX import _formulaic
    _formulaic.IMPLICIT = False
rng = np.random.default_rng(805)
def measure(kind,n,w,T):
    XtX.options(threads=T)
    k = dict(slope=w//2,repeated=w//2,independent=w//2,additive=w-1).get(kind,8)
    def fac(m):
        return pd.Categorical(rng.permutation(np.arange(n)%m))
    d = pd.DataFrame(dict(f=fac(k),g=fac(k if kind=="independent" else w//8),x=rng.normal(size=n)))
    if kind=="repeated":
        d["x"] = rng.choice([-1.,1.],n)
    D = design_matrix("~ "+dict(slope="f*x",repeated="f*x",additive="f+x",independent="f+g+x",
                                     crossed="f*g",overlap="f*g+x")[kind],d)
    p = D.p
    M = rng.normal(size=(p,p))
    V = np.asfortranarray(M.T @ M / p)
    stock = _ops.quad_sparse_rows(D)
    run = lambda: quadratic_diagonal(D,V)
    ref = _ops.quad(D,V)
    assert ref is not None and D.structured
    for mode in (False, True):
        D._cache["quad_sparse"] = mode
        assert _ops.quad_sparse_rows(D) == mode
        q = run()
        assert np.max(abs(q-ref))<1e-9
        if not mode:
            assert np.all(q==ref)
    reps = 4 if n==4096 else 1
    t = np.zeros((3,5))
    for j in range(5):
        for i in rng.permutation(3):
            D._cache["quad_sparse"] = [False,True,stock][i]
            start = time.perf_counter()
            for _ in range(reps):
                run()
            t[i,j] = (time.perf_counter()-start)*1000/reps
    return [kind,n,p,T,None,int(stock),*np.median(t,axis=1),np.max(abs(q-ref))]
with open(sys.argv[1],"w") as f:
    writer = csv.writer(f,lineterminator="\n")
    writer.writerow("type n p threads visits stock table rows stock_ms maxdiff".split())
    for args in itertools.product(["slope","repeated","additive","independent","crossed","overlap"],
                                  [4096,200000],[64,128,512],[1,2]):
        if explicit and args[2:] != (512,1):
            continue
        writer.writerow(measure(*args))
