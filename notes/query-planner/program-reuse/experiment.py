"""Isolated one-rows-instruction execution prototype for repeated logistic regression."""
import csv
import gc
from statistics import median
import sys
from time import perf_counter_ns, thread_time_ns
import weakref
import numpy as np
from scipy.special import expit
import XtX
from XtX import _core


def expression(d, y, b, loss):
    eta = d @ b
    mu = expit(eta)
    weights = mu * (1. - mu)
    rhs = d.T @ (y - mu)
    gram = d.crossprod(weights=weights)
    return (gram, rhs, np.sum(np.log1p(np.exp(eta)) - y * eta)) if loss else (gram, rhs)


def fresh(d, y, b, loss=True):
    with XtX.design_fuse() as f:
        return f.compute(expression(d, y, b, loss))


class Program:
    """Bound to one graph function. No numerical values in the key."""

    def __init__(self, mode):
        self.mode = mode
        self.key = None
        self.builds = self.declines = 0
        self.cap = None

    def compile(self, d, y, b, loss):
        with XtX.design_fuse() as f:
            vals = expression(d, y, b, loss)
            _, steps = f._plan(f._state(vals))
            if [name for name, ids in steps] != ["rows", "collect"]:
                return False
            gram, rhs, total, x, beta, g, h, value, ndim, logical, k, m, *rest = steps[0][1]
            arg = lambda i: f.outside.values[-1-i]
            if (x >= 0 or beta >= 0 or arg(x) is not d or arg(beta) is not b or m or ndim != 1
                    or logical or (gram,rhs,total) != (vals[0].number, vals[1].number, vals[2].number if loss else -1)):
                return False
            # Only references to the response slot and expression literals may survive.
            slots = []
            for i in rest[:k]:
                if i >= 0:
                    return False
                if arg(i) is y:
                    slots.append(None)
                elif type(arg(i)) is float:
                    slots.append(arg(i))
                else:
                    return False
            self.slots = tuple(slots)
            self.ops = np.asarray(rest[k:], dtype=np.intc).reshape(-1, 3)
            self.ops.flags.writeable = False
            self.roots = g, h, value
            if self.mode != 'words':
                self.cap = _core.execution(self.mode == 'pool')
            self.builds += 1
            return True

    def __call__(self, d, y, b, loss=True):
        x = d._dense
        if (x is not None and d._scale is None and x.flags.forc and x.shape == d.shape
                and np.geterr()['under'] == 'ignore' and y.shape == (d.n,) and b.shape == (d.p,)
                and y is not b and all(type(v) is np.ndarray and v.dtype == np.float64 and v.flags.aligned
                                     for v in (x,y,b)) and y.flags.c_contiguous and b.flags.c_contiguous):
            threads = d._threads()
            key = (x.shape,x.strides,y.strides,b.strides,threads,loss)
            if self.key != key:
                self.key = key if self.compile(d,y,b,loss) else None
            if self.key is not None:
                operands = tuple(y if v is None else v for v in self.slots)
                args = x,b,self.ops,operands,*self.roots,threads
                ans = _core.tile_expr(*args) if self.cap is None else _core.tile_expr(*args,self.cap)
                if ans is not None:
                    return (ans[0], ans[1], np.float64(ans[2])) if loss else ans[:2]
        self.declines += 1
        return fresh(d,y,b,loss)


def fit(fn, d, y):
    b = np.zeros(d.p)
    for it in range(1, 26):
        info, score, loss = fn(d,y,b)
        step = np.linalg.solve(info,score)
        b = b + step
        if np.max(np.abs(step)) <= 1e-9:
            return it,b,loss
    raise RuntimeError('no convergence')


def data(n,p,seed):
    r = np.random.default_rng(seed)
    x = np.asfortranarray(r.standard_normal((n,p)))
    x[:,0] = 1
    y = (r.random(n) < expit(x @ r.normal(size=p)*.15)).astype(float)
    return XtX.from_array(x), y


def check():
    XtX.options(threads=1)
    fn = Program('pool')
    d,y = data(500,4,81)
    b = np.zeros(4)
    info,score,loss = fn(d,y,b)
    old = info.copy()
    x = d._dense
    refs = [weakref.ref(v) for v in (d,x,y,b)]
    y[:] = 1-y
    x[0,1] += 2.
    b[2] = .17
    for a,v in zip(fn(d,y,b),fresh(d,y,b)):
        np.testing.assert_array_equal(a,v)
    np.testing.assert_array_equal(old,info)
    del d,x,y,b
    gc.collect()
    assert all(r() is None for r in refs)
    d,y = data(500,4,82)
    b = np.zeros(4)
    fn(d,y,b)
    assert fn.builds == 1
    fn(d,y,b,False)
    assert fn.builds == 2
    d,y = data(400,5,55)
    b = np.zeros(5)
    fn(d,y,b)
    assert fn.builds == 3
    for z in (y[::-1],y.astype('f'),np.full_like(y,np.nan)):
        for a,v in zip(fn(d,z,b),fresh(d,z,b)):
            np.testing.assert_allclose(a,v,equal_nan=True)
    assert fn.declines == 3
    fn(d,y,b)
    assert fn.builds == 3
    assert _core.execution_stats(fn.cap)[0] == 1
    with np.errstate(under='warn'):
        fn(d,y,b)
    assert fn.declines == 4
    XtX.options(threads=4)
    fn(d,y,b)
    assert fn.builds == 4
    d = XtX.from_array(np.ascontiguousarray(d._dense))
    for a,v in zip(fn(d,y,b),fresh(d,y,b)):
        np.testing.assert_array_equal(a,v)
    assert fn.builds == 4 and fn.declines == 4
    words = fn.ops.copy()
    words[-1,0] = -1
    operands = tuple(y if v is None else v for v in fn.slots)
    assert _core.tile_expr(d._dense,b,words,operands,*fn.roots,d._threads(),fn.cap) is None
    print("invalidation and lifetime checks passed",file=sys.stderr)


def bench(n,p,threads):
    XtX.options(threads=threads)
    d,y = data(n,p,42)
    seed = np.random.default_rng(81)
    ref = fit(fresh,d,y)
    modes = ['fresh','words','compiled','pool']
    times = {m:[] for m in modes}
    cold = {m:[] for m in modes}
    warm = {m:[] for m in modes}
    cold_fits = {m:[] for m in modes}
    stats = {}
    for _ in range(9):
        for mode in seed.permutation(modes):
            start = clock()
            it,coef,loss = fit(fresh if mode == 'fresh' else Program(mode), d, y)
            cold_fits[mode].append((clock()-start)/1e3)
            assert it==ref[0] and loss==ref[2]
            np.testing.assert_array_equal(coef,ref[1])
            b = np.zeros(p)
            start = clock()
            fn = fresh if mode=='fresh' else Program(mode)
            fn(d,y,b)
            cold[mode].append((clock()-start)/1e3)
            start = clock()
            fn(d,y,b)
            warm[mode].append((clock()-start)/1e3)
            start = clock()
            it,coef,loss = fit(fn,d,y)
            times[mode].append((clock()-start)/1e3)
            assert it==ref[0] and loss==ref[2]
            np.testing.assert_array_equal(coef,ref[1])
            if mode != 'fresh':
                assert fn.builds==1 and not fn.declines
            stats[mode] = _core.execution_stats(fn.cap) if mode in ('compiled','pool') else ('',)*4
    for mode in modes:
        writer.writerow([threads,n,p,mode,it,*(round(median(z[mode]),3) for z in (cold,warm,cold_fits,times)),*stats[mode]])
    sys.stdout.flush()


cpu = '--cpu' in sys.argv
clock = thread_time_ns if cpu else perf_counter_ns
check()
writer = csv.writer(sys.stdout,lineterminator='\n')
writer.writerow('threads n p mode iterations cold_us warm_us cold_fit_us warm_fit_us compiles retained_bytes allocs reuses'.split())
for threads in ([1] if cpu else [1,4]):
    for n,p in [(128,4),(4096,16),(32768,32),(1024,64)]:
        bench(n,p,threads)
