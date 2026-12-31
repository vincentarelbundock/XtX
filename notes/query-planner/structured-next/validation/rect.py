import csv, sys, resource
from statistics import median
from time import perf_counter_ns

import numpy as np
import pandas as pd
import XtX
from XtX import _core
from XtX._algebra import _gram_sel,_sel_pays
from _frames import design_matrix
rng=np.random.default_rng(745)
write=csv.writer(sys.stdout,lineterminator="\n").writerow
write("kind n p t weighted groups shape na nb rect_us rows_us full_us validation_us gather_us rss_kib max_diff".split())
def draw(k,n,p):
    if k=="mixed":
        df=pd.DataFrame(dict(z=rng.integers(-3,4,size=n),b=rng.random(n)<.5,x=rng.normal(size=n),
                             f=pd.Categorical(np.arange(n)%(p-3),categories=range(p-3))))
        return design_matrix("~z+b+x+f",df)
    if k=="dense":
        block=dict(names=[f"x{i}" for i in range(p)],values=list(rng.normal(size=(p,n))))
    elif k=="factor":
        block=dict(names=[f"f{i}" for i in range(p)],codes=rng.integers(p,size=n),positions=list(range(p)))
    elif k=="interaction":
        df=pd.DataFrame(dict(f=pd.Categorical(np.arange(n)%8),g=pd.Categorical(np.arange(n)%(p//16)),x=rng.normal(size=n)))
        return design_matrix("~x*f*g",df)
    return XtX.from_blocks([block],n=n)
def run(k,n,p,g):
    d=draw(k,n,p)
    assert d.structured and d.p==p,(k,d.p)
    X=np.asarray(d)
    labels=None if g==1 else rng.permutation(np.arange(n,dtype=np.int32)%g+1)
    idx=[np.flatnonzero(labels==j) for j in range(1,g+1)] if g>1 else []
    axis=np.arange(p,dtype=np.int32)
    shapes={"strip8":(axis[:8],axis),"strip9":(axis[:9],axis),"square":(axis[:32],axis[:32]),
            "dup":(rng.choice(axis,73),rng.choice(axis,59)),
            "near":(rng.permutation(axis)[:-8],rng.permutation(axis)[:-8])}
    if p==128 and g==1:
        shapes.update(strip7=(axis[:7],axis),left7=(axis,axis[:7]),left8=(axis,axis[:8]),left9=(axis,axis[:9]),
                      scatter=(rng.permutation(axis)[:32],rng.permutation(axis)[:32]),all=(axis,axis))
    for w in (None,rng.normal(size=n)):
        tmp=X if w is None else w[:,None]*X
        ref=X.T@tmp if g==1 else np.stack([X[ii].T@tmp[ii] for ii in idx])
        for t in (1,4):
            XtX.options(threads=t)
            for shape,(a,b) in shapes.items():
                ix=np.ix_(a,b) if g==1 else np.ix_(np.arange(g),a,b)
                def compute(x,v,rect):
                    if rect:return _core.rect(x._core_design(),a,b,v,t)
                    return _core.gram(x._core_design(),v,None,t,())[np.ix_(a,b)]
                def product(rect):
                    if g==1:return compute(d,w,rect)
                    return np.stack([compute(d[ii],None if w is None else w[ii],rect) for ii in idx])
                methods=[lambda:product(True),lambda:_gram_sel(d,a,cy=b,w=w,codes=labels,G=g),
                         lambda:product(False),lambda:_sel_pays(d,len(a),len(b),w),lambda:ref[ix]]
                target=ref[ix]
                err=0.
                for f in methods[:3]:
                    z=f()
                    assert z.shape==target.shape
                    err=max(err,float(np.max(np.abs(z-target))))
                assert err<1e-8,err
                times=[[] for f in methods]
                for i in range(5):
                    for j in rng.permutation(5):
                        start=perf_counter_ns()
                        methods[j]()
                        times[j].append((perf_counter_ns()-start)/1000)
                write([k,n,p,t,int(w is not None),g,shape,len(a),len(b)]+[round(median(v),2) for v in times]+
                      [resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,err])
                sys.stdout.flush()
for k in ("mixed","interaction","factor","dense"):
    for params in ((64,256,1),(128,128,1),(16384,128,1),(32768,128,4)):run(k,*params)
