"""Measure the isolated in-memory transform without factoring a p x p Gram."""
import sys, warnings, resource, time
import numpy as np
import pandas as pd
import XtX
from XtX import _qr
from _frames import design_matrix

mode,p,n,t = sys.argv[1:]
p,n,t = map(int,(p,n,t))
XtX.options(threads=t)
L = p//2
g = np.random.default_rng(30)
f = pd.Categorical(np.arange(n)%L,categories=np.arange(L))
d = pd.DataFrame(dict(x=1e5+g.standard_normal(n),f=f,b=g.random(n)>.5))
D = design_matrix('~ f + f:x' + (' + b' if p%2 else ''),d)
assert D.p == p
def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
start = rss()
with warnings.catch_warnings(record=True) as w:
    t0 = time.perf_counter()
    a = _qr._centering(D)
    elapsed = time.perf_counter()-t0
peak=rss()
err=''
if a is not None:
    T,X = a
    # Selected rows keep the reference bounded even for tall designs.
    j = np.linspace(0,n-1,min(10,n),dtype=int)
    err = np.max(abs(np.asarray(D._rows(j))@T-np.asarray(X._rows(j))))
print('python',mode,p,n,t,int(a is not None),elapsed,start,peak,err,len(w),sep=',')
