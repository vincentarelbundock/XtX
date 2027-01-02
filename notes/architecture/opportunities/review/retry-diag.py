"""Small single-thread switch ablations. Run with retry-diag-run.sh."""
import gc
import hashlib
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
import numpy as np
import XtX

switch, variant = sys.argv[1:]
assert os.sched_getaffinity(0) == {7}
assert Path(XtX._core.__file__).resolve().is_relative_to(Path(variant).resolve())
XtX.options(threads=1)
gc.disable()
def measure(case, X, K, fn, expected, repeats=7):
    actual = np.asarray(fn())
    np.testing.assert_array_equal(actual, expected)
    digest = hashlib.sha256(np.nan_to_num(actual, nan=0.).tobytes()+np.isnan(actual).tobytes()).hexdigest()
    print('ready', flush=True)
    for _ in range(2):
        order = input()
        fn()
        times=[]
        for _ in range(repeats):
            t = perf_counter_ns()
            fn()
            times.append((perf_counter_ns()-t)/1000.)
        print(switch, variant, order, case, X.n, X.p, K, round(median(times),2), digest, sep='\t', flush=True)

def crossed(n, nf, ng):
    i = np.arange(n)
    f, g = i%nf, (i//nf)%ng
    x = (i%5)-2.
    axes=[dict(codes=f, positions=range(nf)), dict(codes=g, positions=range(ng))]
    info = dict(names=list(map(str,range(nf*ng))), factors=axes)
    X=XtX.from_blocks([dict(names=['1']),info,dict(info, values=[x])],n=n)
    z = np.eye(nf*ng)[g*nf+f]
    return X, np.column_stack([np.ones(n), z, z*x[:,None]])

def retry():
    X,A = crossed(513,4,3)
    for K, bad in [(128,None),(129,None),(129,0),(129,128),(130,129),(193,128),(257,256)]:
        for mode in ('score','project'):
            score = mode == 'score'
            d = X.n if score else X.p
            v = np.asfortranarray((np.arange(d*K).reshape(d,K) % 7)-3.)
            if bad is not None:
                v[0,bad] = np.inf
            op = X.T if score else X
            with np.errstate(invalid='ignore'):
                expected = (A.T if score else A) @ v
                measure(f"{mode}_{bad if bad is not None else 'finite'}",X,K,lambda: op @ v,expected,5)

def diagonal():
    def check(case, X, A, bad=False):
        w = np.arange(X.n)%9-4.
        if bad: w[0]=np.inf
        with np.errstate(invalid='ignore'):
            expected=(A*(w[:,None]*A)).sum(axis=0)
            measure(case, X, 1, lambda: XtX.gram_diagonal(X,weights=w),expected)
    for n, nf, ng in [(17,4,3),(511,4,3),(2049,8,5),(4097,12,8)]:
        X, A = crossed(n,nf,ng)
        check("crossed", X, A)
        check("nonfinite",X,A,True)
        i=np.arange(n)
        x, f = i%5-2., i%nf
        names = list(map(str,range(nf-1)))
        for case, coding in [('indicator', np.eye(nf)[:,1:]),('sum',np.vstack([np.eye(nf-1),-np.ones(nf-1)]))]:
            axes=dict(codes=f,names=names,encoding=coding)
            D=XtX.from_blocks([dict(names=['1']),axes,dict(axes,values=[x])],n=n)
            check(case,D,np.column_stack([np.ones(n),coding[f],x[:,None]*coding[f]]))
        D=XtX.from_blocks([dict(names=['1']),dict(names=['x'],values=[x])],n=n)
        check('numeric',D,np.column_stack([np.ones(n),x]))

(retry if switch == 'retryAll' else diagonal)()
