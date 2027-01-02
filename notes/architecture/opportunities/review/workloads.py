"""Launch once per build in an isolated, single-thread Linux process."""
import gc, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from formulaic import model_matrix
import XtX

version, run = sys.argv[1:]
assert Path(XtX._core.__file__).resolve().is_relative_to(Path(version).resolve())
XtX.options(threads=1)
rng = np.random.default_rng(101)
def memory():
    status = Path('/proc/self/status').read_text()
    return dict((k, int(v.split()[0])) for k,v in (s.split(':',1) for s in status.splitlines() if s.startswith(('VmRSS:', 'VmHWM:'))))

def measure(name, fn, read=np.asarray):
    gc.collect()
    Path('/proc/self/clear_refs').write_text('5\n')
    start = memory()['VmRSS']
    result = fn()
    peak = memory()['VmHWM']
    times = []
    for _ in range(7):
        tick = time.perf_counter_ns()
        fn()
        times.append((time.perf_counter_ns()-tick)/1e6)
    out = np.asarray(read(result))
    assert np.isfinite(out).all()
    print(version, run, name, start, peak, max(0,peak-start), np.linalg.norm(out), *times, sep='\t', flush=True)
    return result

def step(X, b, y):
    p = 1. / (1. + np.exp(-(X @ b)))
    w = p * (1. - p)
    return dict(score=X.T @ (y-p), hess=X.T @ (w[:,None]*X))

def fit(fn):
    b = np.zeros(X.shape[1])
    for _ in range(12):
        z = fn(b)
        delta = np.linalg.solve(z["hess"],z["score"])
        b += delta
        if max(abs(delta)) < 1e-9:
            return b
    raise AssertionError("failed to converge")

n = 40000
x = rng.normal(size=n)
w = rng.random(n)
y = (rng.random(n) < 1/(1+np.exp(-x))).astype(float)
data = pd.DataFrame(dict(x=x,f=pd.Categorical(rng.integers(24,size=n)),g=pd.Categorical(rng.integers(8,size=n))))
def construct(form):
    return model_matrix(form,data,materializer=XtX.FormulaicMaterializer)

if version not in ('noTiles','noCross'):
    for label, form in [('one','~ x + f'),('two','~ x + f + g')]:
        X = measure(label+'_build',lambda:construct(form),lambda a:a.shape)
        b = measure(label+'_logit',lambda:fit(lambda b: step(X,b,y)))
        measure(label+'_prediction',lambda:X@b)
        coef = measure(label+'_wls',lambda:np.linalg.solve(X.crossprod(weights=w),X.T@(w*y)))
        measure(label+'_diag',lambda:XtX.gram_diagonal(X,weights=w))
        if hasattr(XtX,'design_compile'):
            plan = measure(label+'_prepare',lambda:XtX.design_compile(step,designs=('X',),rows=('y',)).bind({'X':X}),lambda a:0)
            got = measure(label+'_prepared_fit',lambda:fit(lambda b:plan(b=b,y=y)))
            np.testing.assert_allclose(got,b,atol=1e-10)
        A = np.asarray(X)
        np.testing.assert_allclose(coef,np.linalg.lstsq(np.sqrt(w[:,None])*A,np.sqrt(w)*y,rcond=None)[0],atol=1e-10)
        np.testing.assert_allclose(b,fit(lambda b:step(A,b,y)),atol=1e-10)

if version != 'noTiles':
    X = measure('cross_build',lambda:construct('~0+f:g+x:f:g'),lambda a:a.shape)
    measure('cross_gram',lambda:X.crossprod(weights=w))
    measure('cross_group',lambda:XtX.design_statistic(X,weights=w,by=XtX.design_groups(X,np.arange(n)%13)).values)
if version != 'noCross':
    for p in (8,48,128):
        A = np.asfortranarray(rng.normal(size=(n,p)))
        X = measure('dense_build'+str(p),lambda:XtX.from_array(A),lambda a:a.shape)
        got = measure('dense_gram'+str(p),lambda:X.crossprod())
        np.testing.assert_allclose(got,A.T@A,atol=1e-9)
