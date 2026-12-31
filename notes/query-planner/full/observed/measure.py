import csv,sys,hashlib,time
import numpy as np
import pandas as pd
import XtX
from _frames import design_matrix
def bench(mode,n,l,T):
    rng=np.random.default_rng(11)
    a=rng.permutation(np.arange(n)%l)
    b=rng.permutation(a)
    if mode=='alias': b=a.copy()
    if mode=='near': a,b=np.arange(n)%l,np.arange(n)//l
    x=rng.normal(size=n)
    w=None
    if mode=='missing': x[0]=np.nan
    if mode=='cancel': w=np.resize([1e16,1.,-1e16,1.],n)
    if mode=='unsafe':
        w=np.ones(n)
        w[1]=np.nan
    form='~ a+b'
    if mode in ('slopes','cancel','missing'): form='~ (a+b)*x'
    if mode=='interaction': form='~ a:c+b:c'
    if mode=='dense': form='~ x+y'
    d=pd.DataFrame(dict(a=pd.Categorical(a),b=pd.Categorical(b),c=pd.Categorical(np.arange(n)%4),
                        x=x,y=rng.normal(size=n)))
    D=design_matrix(form,d)
    XtX.options(threads=T)
    run=lambda:D.crossprod(weights=w)
    ref=run()
    def one():
        start=time.perf_counter()
        z=run()
        return 1000*(time.perf_counter()-start)
    elapsed=np.median([one() for _ in range(9)])
    return [mode,n,l,D.p,T,D.structured,np.unique(a*l+b).size,round(elapsed,5),hashlib.sha256(ref.tobytes()).hexdigest()]
with open(sys.argv[1]+'.csv','w') as f:
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow('case n levels p threads structured ab_seen ms digest'.split())
    for mode,n,l in [('dense',200000,64),('full',131072,128),('near',65535,256),
                     ('sparse',4096,512),('sparse',4096,1024),('alias',4096,512),
                     ('alias',131072,512),('slopes',8192,256),('interaction',8192,128),
                     ('cancel',8192,128),('missing',4096,128),('unsafe',4096,128)]:
        for T in (1,4):
            writer.writerow(bench(mode,n,l,T))
            f.flush()
