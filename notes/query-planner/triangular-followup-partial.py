"""Exact dependencies split constant and varying parts without rotations."""
import runpy
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import mixed as m

ordered = runpy.run_path(str(Path(__file__).with_name("mixed-choices.py")))["run"]


m.lib.pack_tail.argtypes=[m.I]*5+[m.P]*6
m.lib.pack_tail.restype=None


def split(d,u,t,blocked=False):
    ids,cols,var,x=m.patterns(d)
    groups,width=cols.shape
    n,p=d.shape
    # Every column in the transitive closure of a varying right hand
    # side can vary. No edge may cross from V back to C.
    v=np.zeros(p,bool)
    v[cols[var>0]]=True
    for i in range(p):
        if v[i]:
            v[i+1:] |= u[i,i+1:]!=0
    c=np.flatnonzero(~v)
    live=np.flatnonzero(v)
    assert not u[np.ix_(live,c)].any()
    if len(c)==0:
        return m.XtX.quadratic_diagonal(d,factor=u),0
    perm=np.r_[c,live]
    moved=np.where(cols<0,-1,np.argsort(perm)[cols]).astype(np.intc)
    # Constant inputs reaching varying columns still contribute to the
    # suffix. Work from the original factor submatrices, no QR.
    z=np.zeros((groups,p))
    z[np.nonzero(var==0)[0],moved[var==0]]=1
    lhs=m.solve_triangular(u[np.ix_(c,c)],z[:,:len(c)].T,trans='T',check_finite=False).T
    base=np.ascontiguousarray(z[:,len(c):]-lhs@u[np.ix_(c,live)])
    ss=np.ascontiguousarray((lhs*lhs).sum(1))
    r=np.ascontiguousarray(u[np.ix_(live,live)])
    if blocked:
        # One BLAS worker. Use the same panel budget as xtx_factor_quad.
        step=max(1,65536//len(live))
        panel=np.empty((step,len(live)))
        y=ss[ids]
        lookup=m.sc['pointers'](x)
        for start in range(0,n,step):
            size=min(step,n-start)
            m.lib.pack_tail(start,size,len(live),width,len(c),*m.ptr(ids,moved,var),
                            lookup,*m.ptr(base,panel))
            solved=m.solve_triangular(r,panel[:size].T,trans="T",check_finite=False,overwrite_b=True)
            y[start:start+size]+=np.einsum("ji,ji->i",solved,solved)
        return y,len(c)
    work=np.empty((t,len(live)))
    y=np.empty(n)
    m.lib.tail(n,len(live),width,len(c),*m.ptr(ids,moved,var),m.sc['pointers'](x),
               *m.ptr(base,ss,r,y,work),t)
    return y,len(c)


def probe(d,u,name):
    for t in [1,4]:
        m.XtX.options(threads=t)
        def direct():
            return m.XtX.quadratic_diagonal(d,factor=u)
        ref=direct()
        funcs=[direct,lambda:split(d,u,t)[0],lambda:ordered(d,u,t,"order")[0]]
        if t==1:
            funcs.append(lambda:split(d,u,t,True)[0])
        vals,k=split(d,u,t)
        times=np.empty((5,len(funcs)))
        for i,row in enumerate(times):
            for j in np.roll(np.arange(len(funcs)),i):
                start=perf_counter()
                y=funcs[j]()
                row[j]=1000*(perf_counter()-start)
                np.testing.assert_allclose(y,ref,rtol=1e-10,atol=1e-14)
        medians=list(np.round(np.median(times,0),3))
        if t>1:
            medians.append("")
        print(name,d.n,d.p,t,k,*medians,sep=',',flush=True)


if __name__=="__main__":
    print("case,n,p,workers,constant,direct,dependency,ordered,blocked")
    for f in ["x+g+h","g+h+x","x*g+h"]:
        d=m.sc["case"](100000,[32,16],f)
        u=np.linalg.cholesky(d.T@d+np.eye(d.p)).T
        probe(d,u,f)
    # Symmetric pairs make x orthogonal to the indicator columns.
    x=np.tile([-1.,1.],50000)
    df=pd.DataFrame(dict(x=x,g=np.repeat(np.arange(50000)%32,2).astype(str),
                         h=np.repeat((np.arange(50000)//32)%16,2).astype(str)))
    d=m.design_matrix("~x+g+h",df)
    u=np.linalg.cholesky(d.T@d+np.eye(d.p)).T
    probe(d,u,"orthogonal")
    u[1,2]=1e-100
    probe(d,u,"one tiny bridge")
