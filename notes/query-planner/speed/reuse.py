"""Isolated cache of the last structural C plan. No saved operands or results."""
from statistics import median
import csv
import sys
from time import perf_counter_ns as clock
import numpy as np
import XtX
from XtX import _core

plan = _core.plan

def signature(v):
    return (v.dtype.str, v.shape, v.strides, v.flags.aligned) if type(v) is np.ndarray else v


class Replay:
    def __init__(self, mode):
        self.mode = mode
        self.key = None
        self.hits = self.calls = 0
        self.elapsed = 0

    def __call__(self, graph, state, outside, values):
        begin = clock()
        self.calls += 1
        if self.mode == 'fresh':
            out = plan(graph, state, outside, values)
        else:
            key = (tuple(graph), tuple(state), tuple(map(signature, outside)), tuple(map(signature, values)))
            if self.mode == 'warm' and key == self.key:
                self.hits += 1
            else:
                self.key = key
                self.out = plan(graph, state, outside, values)
            out = self.out
        self.elapsed += clock() - begin
        return out


def score(d, y, b, keep=False):
    with XtX.design_fuse() as f:
        r = y - d @ b
        f.output(score=d.T @ r, rss=np.sum(r*r))
        if keep:
            f.output(residual=r)
    return f


def trial(n,p,t):
    XtX.options(threads=t)
    rng = np.random.default_rng(38)
    x = np.asfortranarray(rng.standard_normal((n,p)))
    y = rng.standard_normal(n)
    d = XtX.from_array(x)
    b = rng.standard_normal(p)
    modes = ['fresh','cold','warm']
    stats = {k:[] for k in modes}
    times = {k:[] for k in modes}
    for _ in range(11):
        beta = b.copy()
        for mode in rng.permutation(modes):
            cache = Replay(mode)
            _core.plan = cache
            score(d,y,beta)
            cache.elapsed = cache.calls = cache.hits = 0
            v = beta
            start = clock()
            for step in range(12):
                f = score(d, y, v)
                v = v + (0.01/n)*f['score']
            times[mode].append((clock()-start)/12000)
            stats[mode].append((cache.elapsed/12000, cache.calls, cache.hits))
            np.testing.assert_allclose(f['score'], x.T@(y-x@(v-(0.01/n)*f['score'])),rtol=1e-9,atol=1e-8)
        b = v
    for mode in modes:
        inside, calls, hits = zip(*stats[mode])
        writer.writerow([n,p,t,mode,median(calls),median(hits),median(inside),median(times[mode])])
    # Identical records can be rebound. New roots, types or shapes must
    # reach the native planner. Numerical checks remain in execution.
    _core.plan = Replay('warm')
    for a,z in [(x,y), (x[::-1],y.copy()), (x[:n//2],y[:n//2]), (x,y.astype(np.int64)), (x,y)]:
        a = np.asfortranarray(a)
        for keep in (False,False,True):
            z[0] += 1
            f = score(XtX.from_array(a),z,b,keep)
            r = z-a@b
            np.testing.assert_allclose(f['score'],a.T@r,atol=1e-8)
            if keep:
                np.testing.assert_allclose(f['residual'],r,atol=1e-8)
    z = y.copy()
    score(d,z,b)
    z[-1] = np.nan
    assert np.isnan(score(d,z,b)['rss'])

writer = csv.writer(sys.stdout,lineterminator='\n')
writer.writerow('n p threads mode calls hits native_boundary_us total_us'.split())
try:
    for t in (1,4):
        for n,p in ((64,4),(4096,16),(32768,32)):
            trial(n,p,t)
finally:
    _core.plan = plan
