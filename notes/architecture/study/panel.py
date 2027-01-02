"""One build, input and thread setting per process. See run.py."""
from pathlib import Path
import gc
import os
import resource
import sys
import time
import numpy as np
import pandas as pd
from formulaic import model_matrix
import XtX


def joint(X, w, u):
    return dict(gram=X.T @ (w[:, None] * X), score=X.T @ u)


def read(name, dtype=float):
    return np.fromfile(folder/name, dtype=dtype)


def verify(name, z):
    if name in ('joint', 'separate'):
        return max(verify('gram', z['gram']), verify('score', z['score']))
    if name == 'both':
        return max(verify('gram', z['gram']), verify('plain', z['plain']))
    if name == 'prepared':
        name = 'gram'
    ref = refs[name]
    if name in ('plain', 'gram'):
        assert np.array_equal(z, z.T)
        val = z[np.ix_(keep, keep)]
    elif name == 'group':
        val = z[:, keep]
    else:
        val = z[keep]
    assert val.shape == ref.shape, (name, val.shape, ref.shape)
    err = np.max(abs(val-ref)/(1+abs(ref)))
    assert err < 2e-8, (name, err, val.ravel()[:3], ref.ravel()[:3])
    return err


def sample(fn, count):
    t, c = time.perf_counter_ns(), time.process_time_ns()
    for _ in range(count):
        z = fn()
    return ((time.perf_counter_ns()-t)/1e6/count, (time.process_time_ns()-c)/1e6/count, z)


folder = Path(sys.argv[1])
layout, n, p, threads, reps, ops = sys.argv[2:]
n, p, threads, reps = map(int, (n, p, threads, reps))
assert XtX._core.__file__.startswith(os.environ['XTX_EXPECT']+'/')
XtX.options(threads=threads if threads else None)
Y = read('Y').reshape((n, 8), order='F')
u, w, g = Y[:, 0], read('w'), read('g', np.int32)
keep = read('keep', np.int32)
k = len(keep)
refs = dict(gram=read('gram').reshape((k,k),order='F'), group=read('group').reshape((-1,k),order='F'),
            rhs=read('rhs').reshape((k,8),order='F'))
refs['score'] = refs['rhs'][:, 0]

if layout == 'continuous':
    data = read('X').reshape((n,p),order='F')
else:
    data = pd.DataFrame(dict(x=read('x'), b=read('b',np.int32), f=pd.Categorical(read('f',np.int32))))
    formula = '~ x + b + f' if layout == 'mixed' else '~ x * f'
start = time.perf_counter_ns()
X = XtX.from_array(data) if layout == 'continuous' else model_matrix(formula, data, materializer=XtX.FormulaicMaterializer)
assert X.shape == (n,p)
build = (time.perf_counter_ns()-start)/1e6
start = time.perf_counter_ns()
step = XtX.design_prepare(joint, X, coefficients=None, rows=('w','u'))
prep = (time.perf_counter_ns()-start)/1e6
start = time.perf_counter_ns()
groups = XtX.design_groups(X,g)
coding = (time.perf_counter_ns()-start)/1e6
calls = dict(gram=lambda: X.T @ (w[:, None]*X), rhs=lambda: X.T @ Y,
             group=lambda: XtX.design_statistic(X,'sum',by=groups).values,
             joint=lambda: step(w=w,u=u), separate=lambda: joint(X,w,u))
if 'plain' in ops:
    def pair(X, w):
        return dict(plain=X.T @ X, gram=X.T @ (w[:, None] * X))

    refs['plain'] = data.T @ data
    matrices = XtX.design_prepare(pair, X, coefficients=None, rows=('w',))
    calls.update(plain=lambda: matrices(w=w, outputs="plain")["plain"],
                 prepared=lambda: matrices(w=w, outputs="gram")["gram"], both=lambda: matrices(w=w))
gc.collect()
for name in ops.split(','):
    count = 1
    for rep in range(reps+1):
        wall, cpu, z = sample(calls[name],count)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        err = verify(name, z)
        print(name, rep, count, wall, cpu, peak, err, build, prep, coding, XtX.options()['threads'],
              'structured' if X.structured else 'dense', sep='\t', flush=True)
        if rep == 1:
            count = min(512, max(1, int(6/max(wall, .001))))
