"""Small unpivoted, real, complete designs and indicator contrasts only.
See triangular-followup.md for setup. The harness reuses mixed.py fixtures.
"""
from pathlib import Path
import runpy
import sys
from time import perf_counter
import numpy as np
import pandas as pd
import mixed as m

m.lib.shared.argtypes=m.lib.reduce.argtypes
m.lib.shared.restype=m.ct.c_longlong
ordered=runpy.run_path(str(Path(__file__).with_name("mixed-choices.py")))["run"]


def prepare(d,u,t):
    ids,cols,var,x=m.patterns(d)
    g,w=cols.shape
    p=d.p
    # Group by shared moves. Common columns come first. Resolve ties by
    # original column order. Among references, IDs need not be contiguous.
    counts=np.bincount(cols[cols>=0],minlength=p)
    freq=np.r_[counts,-1][cols]
    order=np.argsort(-freq,axis=1,kind="stable")
    path=np.take_along_axis(cols,order,axis=1)
    groups=np.lexsort(path.T[::-1])
    paths=np.ascontiguousarray(path[groups],dtype=np.intc)
    # Final trailing columns are in reverse order of their moves.
    lens=(path>=0).sum(1)
    backwards=lens[:,None]-1-np.arange(w)
    v=np.take_along_axis(np.take_along_axis(var,order,axis=1),np.maximum(backwards,0),axis=1)
    v[backwards<0]=-1
    keys=np.ascontiguousarray(v[groups],dtype=np.intc)
    ids=np.argsort(groups).astype(np.intc)[ids]
    r=np.ascontiguousarray(u)
    out=np.zeros((g,w,w))
    work=np.empty((t,w+1,p,p))
    moves=m.lib.shared(p,g,w,*m.ptr(paths,r,out,work),t)
    if moves<0:
        raise FloatingPointError("rotation outside finite normal range")
    full=np.where(cols>=0,p-lens[:,None]+np.arange(w)-cols,0).sum()
    def apply():
        h=np.empty(d.n)
        scratch=np.empty((t,w))
        m.lib.small(d.n,w,*m.ptr(ids,out,keys),m.sc["pointers"](x),*m.ptr(h,scratch),t)
        return h
    return apply,moves,full


def bench(n,sizes,f):
    d=m.sc["case"](n,sizes,f)
    u=np.linalg.cholesky(d.T@d+np.eye(d.p)).T
    for t in (1,4):
        m.XtX.options(threads=t)
        direct=lambda:m.XtX.quadratic_diagonal(d,factor=u)
        apply,moves,total=prepare(d,u,t)
        methods=[direct,lambda:m.evaluate(d,u,t,'reduce'),lambda:prepare(d,u,t)[0](),apply,
                 lambda:ordered(d,u,t,'order')[0]]
        truth=direct()
        times=np.empty((5,len(methods)))
        for j,trial in enumerate(times):
            for i in np.roll(np.arange(len(methods)),j):
                start=perf_counter()
                y=methods[i]()
                trial[i]=1000*(perf_counter()-start)
                np.testing.assert_allclose(y,truth,rtol=1e-10,atol=1e-14)
        print(f,n,d.p,t,total,moves,*np.round(np.median(times,axis=0),3),sep=",",flush=True)


def stress():
    print("formula,eps,condition,direct,shared,ordered")
    rng=np.random.default_rng(924)
    for f in ['(x+y)*g','x+y+g+h','(x+y)*g+h']:
        for eps in (1.,1e-6,1e-9,1e-12):
            x=rng.normal(size=5000)
            df=pd.DataFrame(dict(x=x,y=x+eps*rng.normal(size=len(x)),g=rng.choice(list("abcde"),len(x)),
                                 h=rng.choice(list("abc"),len(x))))
            d=m.design_matrix('~ '+f,df)
            q,u=np.linalg.qr(np.asarray(d))
            truth=(q*q).sum(1)
            vals=[m.XtX.quadratic_diagonal(d,factor=u),prepare(d,u,1)[0](),ordered(d,u,1,'order')[0]]
            print(f,eps,'%.3g'%np.linalg.cond(u),*['%.3g'%np.max(abs(y-truth)) for y in vals],sep=',')
    d=m.design_matrix("~ x+g",pd.DataFrame(dict(x=[.25,.5,.25,.5],g=list("abab"))))
    u=np.array([[1.,0.,0.],[0.,1.,1.3e308],[0.,0.,1.3e308]])
    try:
        prepare(d,u,1)
    except FloatingPointError:
        print("extreme case correctly declined",file=sys.stderr)
    else:
        raise AssertionError("expected overflow fallback")


if __name__=="__main__":
    m.XtX.options(threads=1)
    if sys.argv[3:]==['stress']:
        stress()
    else:
        print("formula,n,p,workers,independent_moves,shared_moves,direct,independent,shared,prepared,ordered")
        for args in [(2000,[64],"x*g"),(100000,[64],"x*g"),(100000,[64,8],"x*g+h"),
                     (100000,[32,32],"g+h+x"),(10000,[16,16,16],"x*g+h+j"),
                     (100000,[32,32],"x*g+y*h"),(100000,[100],"(x+y)*g")]:
            bench(*args)
