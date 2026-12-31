"""Follow-up probes. Same arguments and environment as mixed.py."""
import numpy as np
import XtX
from time import perf_counter
import mixed as m


def closed(u,cols):
    # Reachability can be checked by counting outgoing edges preserved.
    # Trailing padding indexes the extra all-zero row/column.
    a=np.pad(u,((0,1),(0,1)))
    counts=np.count_nonzero(a,axis=1)
    r=a[cols[:,:,None],cols[:,None,:]]
    if np.array_equal(counts[cols],np.count_nonzero(r,axis=2)):
        return r


def projected(n,p,ids,cols):
    # Each adjacent swap at column j rotates p-j-1 pairs of entries.
    k=(cols>=0).sum(1,dtype=np.int64)
    stops=p-k[:,None]+np.arange(cols.shape[1])
    swaps=np.where(cols>=0,stops-cols,0)
    pairs=swaps*(2*p-1-cols-stops)//2
    return (6*pairs.sum()+5*swaps.sum()+np.sum((k*k+2*k)[ids]))/(n*(p*p+2*p))


def run(d,u,t,policy):
    ids,cols,var,x=m.patterns(d)
    g,w=cols.shape
    n,p=d.shape
    work=np.empty((t,w))
    out=np.empty(n)
    if policy=='order':
        # Orthogonally retriangularize once, placing every column that
        # varies within a pattern after the cell-constant columns.
        varying=np.zeros(p,bool)
        varying[cols[var>0]]=True
        first=(~varying).sum()
        if varying[:first].any():
            perm=np.argsort(varying,kind='stable')
            u=np.linalg.qr(u[:,perm],mode='r')
            cols=np.where(cols<0,-1,np.argsort(perm)[cols]).astype(np.intc)
        z=np.zeros((g,first))
        z[np.nonzero(var==0)[0],cols[var==0]]=1
        z=m.solve_triangular(u[:first,:first],z.T,trans='T',check_finite=False).T
        v=np.ascontiguousarray(-z@u[:first,first:])
        ss=np.ascontiguousarray((z*z).sum(1))
        s=p-first
        r=np.ascontiguousarray(u[first:,first:])
        scratch=np.empty((t,s))
        m.lib.tail(n,s,w,first,*m.ptr(ids,cols,var),m.sc['pointers'](x),*m.ptr(v,ss,r,out,scratch),t)
        return out,'prefix'
    r=closed(u,cols)
    mode='closed'
    if r is None:
        if projected(n,p,ids,cols)>=1:
            return XtX.quadratic_diagonal(d,factor=u),'direct'
        mode='rotate'
        a=np.ascontiguousarray(u)
        scratch=np.empty((t,p,p))
        r=np.zeros((g,w,w))
        m.lib.reduce(p,g,w,*m.ptr(cols,a,r,scratch),t)
    m.lib.small(n,w,*m.ptr(ids,r,var),m.sc['pointers'](x),*m.ptr(out,work),t)
    return out,mode


m.lib.tail.argtypes=[m.I]*4+[m.P]*9+[m.I]
m.lib.tail.restype=None


def bench(n,sizes,f):
    d=m.sc['case'](n,sizes,f)
    u=np.linalg.cholesky(d.T@d+np.eye(d.p)).T
    ids,cols,_,_=m.patterns(d)
    for t in (1,4):
        XtX.options(threads=t)
        ref=XtX.quadratic_diagonal(d,factor=u)
        methods=[lambda:(XtX.quadratic_diagonal(d,factor=u),'direct'),
                 lambda:run(d,u,t,'structural'),lambda:run(d,u,t,'order')]
        times=np.empty((5,3))
        for i,row in enumerate(times):
            for j in np.roll(np.arange(3),i):
                start=perf_counter()
                y,mode=methods[j]()
                row[j]=(perf_counter()-start)*1000
                if j==1:
                    choice=mode
                np.testing.assert_allclose(y,ref,rtol=1e-9,atol=1e-14)
        print(f,n,d.p,t,len(cols),choice,round(projected(n,d.p,ids,cols),4),
              *np.round(np.median(times,axis=0),3),sep=',',flush=True)


if __name__=='__main__':
    print('formula,n,p,workers,groups,choice,flop_ratio,direct,structural,ordered')
    for args in [(100000,[100],'0+g+g:x+g:y'),(100000,[100],'(x+y)*g'),
                 (100000,[64],'x*g'),(2000,[64],'x*g'),(10000,[64],'x*g'),
                 (100000,[64,8],'x*g+h'),(100000,[32,32],'x+g+h'),(100000,[32,32],'g+h+x'),
                 (10000,[16,16,16],'x*g+h+j'),(100000,[4],'x*g')]:
        bench(*args)
