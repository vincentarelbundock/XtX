"""Compare ways of solving for mixed designs. See mixed.md."""
import ctypes as ct
import runpy
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from _frames import design_matrix
import XtX

sc = runpy.run_path(str(Path(__file__).with_name("factor-scopes.py")))
lib = ct.CDLL(sys.argv[2])
I, P = ct.c_int, ct.c_void_p
lib.reduce.argtypes = [I]*3+[P]*4+[I]
lib.small.argtypes = [I]*2+[P]*6+[I]
lib.sparse.argtypes = [I]*3+[P]*8+[I]+[P]*4+[I]
for fn in [lib.reduce,lib.small,lib.sparse]:
    fn.restype = None


def ptr(*args):
    return [a.ctypes.data for a in args]


def patterns(d):
    # Each indicator-coded term contributes at most one scalar per row.
    # Only observed combinations, never the Cartesian product.
    terms = d._structure.terms
    fac = {c.var:c.codes for t in terms for c in t.components if c.kind=='f'}
    assert all(k.flags.c_contiguous and k.dtype==np.intc and k.min()>0 for k in fac.values())
    ids, rows = sc['index'](list(fac.values()))
    g, w = len(rows), len(terms)
    cols = np.full((g,w), d.p, dtype=np.intc)
    var = np.full_like(cols,-1)
    x = {():None}
    for j,t in enumerate(terms):
        key = tuple(c.var for c in t.components if c.kind=='n')
        if key not in x:
            v = None
            for c in t.components:
                if c.kind=='n':
                    assert c.values.shape[1]==1
                    v = c.values[:,0] if v is None else v*c.values[:,0]
            x[key] = np.ascontiguousarray(v,dtype=float)
        active = np.ones(g, dtype=bool)
        index = np.zeros(g, dtype=np.intc)
        stride = 1
        for c in t.components:
            if c.kind=='f':
                assert c.cmap is not None
                col = c.cmap[c.codes[rows]-1]
                active &= col>=0
                index += stride*col
                stride *= len(c.names)
        assert stride==t.count
        cols[active,j] = t.off+index[active]
        var[active,j] = list(x).index(key)
    order = np.argsort(cols,axis=1)
    cols = np.take_along_axis(cols,order,axis=1)
    cols[cols==d.p] = -1
    return ids, cols, np.take_along_axis(var,order,axis=1), list(x.values())


def compress(r, var):
    # Leave one column per distinct RHS. Differences have zero RHS.
    # Batched QR per distinct layout (including reference levels).
    layouts, which = np.unique(var,axis=0,return_inverse=True)
    which = which.ravel()
    w = max(len(set(v)-{-1}) for v in layouts)
    out = np.zeros((len(var),w,w))
    keys = np.full((len(var),w),-1,dtype=np.intc)
    for h,layout in enumerate(layouts):
        mask = which==h
        v = layout[layout>=0]
        vals, first = np.unique(v,return_index=True)
        a = r[mask,:len(v),:len(v)]
        cols = [a[:,:,j]-a[:,:,first[i]] for j,k in enumerate(v)
                for i in [np.searchsorted(vals,k)] if first[i]!=j]
        cols += [a[:,:,j] for j in first]
        m = len(vals)
        out[mask,:m,:m] = np.linalg.qr(np.stack(cols,axis=2),mode='r')[:,-m:,-m:]
        keys[mask,:m] = vals
    return out,keys


def evaluate(d,u,t,method):
    ids, cols, var, x = patterns(d)
    g,w = cols.shape
    n,p = d.shape
    out = np.empty(n)
    lookup = sc['pointers'](x)
    if method in ('reduce','compact'):
        a = np.ascontiguousarray(u)
        work = np.empty((t,p,p))
        r = np.zeros((g,w,w))
        lib.reduce(p,g,w,*ptr(cols,a,r,work),t)
        if method=='compact':
            r,var = compress(r,var)
            w = var.shape[1]
        tmp = np.empty((t,w))
        lib.small(n,w,*ptr(ids,r,var),lookup,*ptr(out,tmp),t)
    else:
        row,col = np.nonzero(np.triu(u,1))
        start = np.cumsum(np.r_[0,np.bincount(row,minlength=p)],dtype=np.intc)
        a = u[row,col]
        to = col.astype(np.intc)
        diag = u.diagonal().copy()
        l = int(cols[var>0].min()) if method=='prefix' else 0
        base = norm = np.empty(0)
        if l:
            base = np.zeros((g,p))
            active = (cols>=0)&(cols<l)
            base[np.nonzero(active)[0],cols[active]]=1
            z = solve_triangular(u[:l,:l],base[:,:l].T,trans='T',check_finite=False).T
            base[:,l:] = -z@u[:l,l:]
            norm = (z*z).sum(1)
        tmp = np.empty((t,p))
        lib.sparse(n,p,w,*ptr(ids,cols,var),lookup,*ptr(diag,start,to,a),l,*ptr(base,norm,out,tmp),t)
    return out


def stress():
    print('formula,noise,condition,method,relative_l2,max_abs')
    for f in ['(x+y)*g','0+g+g:x+g:y']:
        for eps in [1.,1e-4,1e-8,1e-12]:
            rng=np.random.default_rng(25)
            x=rng.normal(size=4000)
            df=pd.DataFrame(dict(x=x,y=x+eps*rng.normal(size=len(x)),g=rng.choice(list('abcd'),len(x))))
            d=design_matrix('~'+f,df)
            a=np.asarray(d)
            q,u=np.linalg.qr(a)
            truth=(q*q).sum(1)
            for method in ['direct','reduce','compact','sparse','prefix']:
                y=XtX.quadratic_diagonal(d,factor=u) if method=='direct' else evaluate(d,u,1,method)
                print(f,eps,'%.3g'%np.linalg.cond(u),method,'%.3g'%(np.linalg.norm(y-truth)/np.linalg.norm(truth)),
                      '%.3g'%np.max(abs(y-truth)),sep=',')


def bench(n,levels,f):
    d=sc['case'](n,levels,f)
    u=np.linalg.cholesky(d.T@d+np.eye(d.p)).T
    _,cols,var,_=patterns(d)
    l=int(cols[var>0].min())
    reach=np.zeros((len(cols),d.p),bool)
    reach[np.nonzero(cols>=0)[0],cols[cols>=0]]=True
    for i in range(d.p):
        reach[:,i+1:] |= reach[:,i,None] & (u[i,i+1:]!=0)
    for t in (1,4):
        XtX.options(threads=t)
        def cov():
            inv=np.linalg.inv(u)
            return XtX.quadratic_diagonal(d,inv@inv.T)
        def direct():
            return XtX.quadratic_diagonal(d,factor=u)
        methods=[direct,cov]+[lambda m=m:evaluate(d,u,t,m) for m in ['reduce','compact','sparse','prefix']]
        if f=='i*g+flag':
            methods.append(lambda:sc['exact'](d,u)[0])
        ref=direct()
        times=np.full((5,7),np.nan)
        for i,row in enumerate(times):
            for j in np.roll(np.arange(len(methods)),i):
                start=perf_counter()
                y=methods[j]()
                row[j]=(perf_counter()-start)*1000
                np.testing.assert_allclose(y,ref,rtol=1e-9,atol=1e-14)
        print(f,n,d.p,t,len(cols),cols.shape[1],l,round(reach.mean(),4),
              *np.round(np.median(times,0),3),sep=',',flush=True)


if __name__=='__main__':
    XtX.options(threads=1)
    if sys.argv[3:] == ['stress']:
        stress()
    else:
        print('formula,n,p,workers,groups,width,prefix,reachable,direct,cov,reduce,compact,sparse,partial,exact')
        for args in [(100000,[16],'x*g'),(100000,[64],'x*g'),(2000,[64],'x*g'),
                     (100000,[100],'(x+y)*g'),(100000,[100],'0+g+g:x+g:y'),
                     (100000,[64,8],'x*g+h'),(100000,[32,32],'g+h+x'),(100000,[64],'i*g+flag'),
                     (100000,[8,8],'g*h+x'),(100000,[4],'x*g'),(10000,[16,16,16],'x*g+h+j')]:
            bench(*args)
