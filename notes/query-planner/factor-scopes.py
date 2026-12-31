"""Research harness only. See factor-scopes.md for assumptions and commands."""
import ctypes as ct
import itertools
import resource
import sys
import time
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from _frames import design_matrix
import XtX

lib = ct.CDLL(sys.argv[1])
lib.intern.argtypes = [ct.c_int]*2 + [ct.c_void_p]*3
lib.evaluate.argtypes = [ct.c_int]*3 + [ct.c_void_p]*4 + [ct.c_int, ct.c_void_p]
lib.evaluate.restype = None


def pointers(arr):
    return (ct.c_void_p * len(arr))(*(a.ctypes.data if a is not None else None for a in arr))


def index(keys):
    if not keys:
        return None, np.zeros(1, dtype=np.intc)
    ids = np.empty(len(keys[0]), dtype=np.intc)
    rows = np.empty_like(ids)
    m = lib.intern(len(ids), len(keys), pointers(keys), ids.ctypes.data, rows.ctypes.data)
    if m < 0:
        raise MemoryError
    return ids, rows[:m].copy()


def prepare(d, upper):
    # One table per (set of categorical variables, numeric monomial).
    factors, weights, terms = {}, {}, {}
    for t in d._structure.terms:
        scope = tuple(sorted(c.var for c in t.components if c.kind == "f"))
        monomial = tuple(c.var for c in t.components if c.kind == "n")
        terms.setdefault(scope, {}).setdefault(monomial, []).append(t)
        if monomial not in weights:
            v = None
            for c in t.components:
                if c.kind == "n":
                    assert c.values.shape[1] == 1
                    v = c.values[:, 0] if v is None else v*c.values[:, 0]
            weights[monomial] = None if v is None else np.ascontiguousarray(v, dtype=float)
        for c in t.components:
            if c.kind == "f":
                assert c.codes.dtype == np.intc and c.codes.flags.c_contiguous
                factors[c.var] = c.codes
    # Absorb smaller scopes only when a larger one already has that monomial.
    for scope, group in terms.items():
        for key in list(group):
            for parent, other in terms.items():
                if key in other and set(scope) < set(parent):
                    other[key].extend(group.pop(key))
                    break
    sources, blocks = [], []
    for scope, group in terms.items():
        if not group:
            continue
        if len(scope) == 1:
            c = next(c for t in next(iter(group.values())) for c in t.components if c.kind == "f")
            ids = c.codes - 1
            rows = np.arange(c.nrc)
        else:
            ids, rows = index([factors[s] for s in scope])
        for key, parts in group.items():
            b = np.zeros((len(rows), d.p))
            for t in parts:
                table = np.ones((len(rows), 1))
                for c in t.components:
                    if c.kind == "f":
                        block = c.dense_contrast()
                        if len(scope) > 1:
                            block = block[c.codes[rows]-1]
                        table = (block[:, :, None]*table[:, None, :]).reshape(len(rows), -1)
                b[:, t.off:t.off+t.count] = table
            sources.append((ids, key))
            blocks.append(b)
    B = np.concatenate(blocks)
    sizes = [len(a) for a in blocks]
    z = solve_triangular(upper, B.T, trans='T', check_finite=False).T
    return [(ids, key, a) for (ids, key), a in zip(sources, np.split(z, np.cumsum(sizes)[:-1]))], weights


def run(d, upper, threads, joint=False):
    parts, weights = prepare(d, upper)
    count = sum(len(a) for _, _, a in parts)
    groups = 0
    if joint == 'structural':
        joint = len({id(i) for i, _, _ in parts if i is not None}) == 1
    if joint:
        # Compress just the tuples present. Bound the temporary tall QR stack.
        keys = {id(i): i for i, _, _ in parts if i is not None}
        if len(keys) == 1:
            ids = next(iter(keys.values()))
            rows = np.arange(next(len(a) for i, _, a in parts if i is not None))
            direct = True
        else:
            ids, rows = index(list(keys.values()))
            direct = False
        groups = len(rows)
        w = len(weights)
        basis = np.empty((groups, w, w))
        batch = max(1, 65536 // (d.p*w))
        for start in range(0, groups, batch):
            ix = rows[start:start+batch]
            b = np.zeros((len(ix), w, d.p))
            for code, key, a in parts:
                offsets = 0 if code is None else ix if direct else code[ix]
                b[:, list(weights).index(key)] += a[offsets]
            basis[start:start+len(ix)] = np.linalg.qr(b.transpose(0, 2, 1), mode="r")
        parts = [(ids, key, basis[:, :, j]) for j, key in enumerate(weights)]
    codes, names, tables = zip(*parts)
    tables = [np.ascontiguousarray(t) for t in tables]
    values = [weights[key] for key in names]
    out = np.empty(d.n)
    width = tables[0].shape[1]
    work = np.empty((threads, width))
    lib.evaluate(d.n, width, len(parts), pointers(codes), pointers(tables), pointers(values),
                 out.ctypes.data, threads, work.ctypes.data)
    return out, count, groups


def case(n, sizes, formula, seed=298):
    rng = np.random.default_rng(seed)
    data = {k: rng.integers(0, s, n).astype(str) for k, s in zip("ghjk", sizes)}
    data.update(x=rng.normal(size=n), y=rng.normal(size=n), i=rng.integers(0, 4, n),
                flag=rng.integers(0, 2, n).astype(bool))
    return design_matrix("~ "+formula, pd.DataFrame(data))


def structural(d, u, threads):
    # Dense: no categorical structure to exploit. No row count or timing parameter.
    if not any(c.kind == "f" for term in d._structure.terms for c in term.components):
        return XtX.quadratic_diagonal(d, factor=u)
    return run(d, u, threads, 'structural')[0]


def exact(d, u):
    # Byte-identical component inputs imply identical rows. This harness
    # has only unscaled structured data with complete finite inputs.
    keys = {}
    for t in d._structure.terms:
        for c in t.components:
            if c.kind == 'f':
                keys[c.var, 'f'] = c.codes
            else:
                for j, name in enumerate(c.names):
                    value = np.ascontiguousarray(c.values[:,j], dtype=np.float64)
                    bits = value.view(np.intc).reshape(d.n, 2)
                    for h in (0, 1):
                        keys[c.var, 'n', name, h] = np.ascontiguousarray(bits[:, h])
    ids, rows = index(list(keys.values()))
    if len(rows) == d.n:
        return XtX.quadratic_diagonal(d, factor=u), d.n
    y = XtX.quadratic_diagonal(d._rows(rows), factor=u)
    return (np.full(d.n, y[0]) if ids is None else y[ids]), len(rows)


def reuse():
    print('formula,n,p,workers,distinct,solve_ms,reuse_ms,max_abs')
    for n, sizes, f in [(100000,[64],'g'),(100000,[64],'i*g+flag'),(100000,[32,32],'g+h'),
                        (100000,[32]*4,'g+h+j+k'),(100000,[64],'x*g'),(100000,[4],'x*g'),
                        (100000,[],'x+y+i'), (2000,[64,8],'g+h')]:
        d = case(n, sizes, f)
        u = np.linalg.cholesky(d.T@d + np.eye(d.p)).T
        for t in (1, 4):
            XtX.options(threads=t)
            def solve():
                return XtX.quadratic_diagonal(d, factor=u)
            ref = solve()
            y, distinct = exact(d, u)
            np.testing.assert_allclose(y, ref, rtol=1e-12)
            times = np.empty((5,2))
            for rep,row in enumerate(times):
                for j in (rep%2,1-rep%2):
                    start = time.perf_counter()
                    solve() if j == 0 else exact(d,u)
                    row[j] = (time.perf_counter()-start)*1000
            print(f,n,d.p,t,distinct,*np.round(np.median(times,axis=0),3),np.max(abs(y-ref)),sep=',',flush=True)


def stress():
    XtX.options(threads=1)
    print('repeats,eps,cond,solve,covariance,local,joint,structural,reuse')
    for repeats, eps in itertools.product((1, 10), (1., 1e-4, 1e-8, 1e-12)):
        rng = np.random.default_rng(25)
        x = rng.normal(size=4000 // repeats)
        df = pd.DataFrame(dict(x=x, y=x+eps*rng.normal(size=len(x)), g=rng.choice(list('abcd'), len(x))))
        d = design_matrix("~ (x+y)*g", pd.concat([df]*repeats,ignore_index=True))
        q, u = np.linalg.qr(np.asarray(d))
        truth = (q*q).sum(axis=1)
        inv = np.linalg.inv(u)
        ys = [XtX.quadratic_diagonal(d, factor=u), XtX.quadratic_diagonal(d, inv@inv.T),
              run(d,u,1)[0],run(d,u,1,True)[0],structural(d,u,1),exact(d,u)[0]]
        np.testing.assert_allclose(ys[0], ys[-1], rtol=1e-12)
        print(repeats, eps, '%.2g'%np.linalg.cond(u), *['%.3g'%np.max(abs(y-truth)) for y in ys], sep=',')


def memory(method):
    XtX.options(threads=1)
    d = case(100000, [32]*4, 'x*g+h+j+k')
    u = np.linalg.cholesky(d.T @ d + np.eye(d.p)).T
    def covariance():
        inv = np.linalg.inv(u)
        return XtX.quadratic_diagonal(d, inv @ inv.T)
    methods = dict(cov=covariance, solve=lambda: XtX.quadratic_diagonal(d, factor=u),
                   local=lambda: run(d,u,1)[0], joint=lambda: run(d,u,1,True)[0],
                   structural=lambda: structural(d,u,1))
    # Linux peak RSS reset for this process only.
    with open('/proc/self/clear_refs', 'w') as reset:
        reset.write('5')
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    y = methods[method]()
    print(method, (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss-base)/1024, y.sum(),flush=True)



def bench(n, sizes, formula):
    d = case(n, sizes, formula)
    u = np.linalg.cholesky(d.T @ d + np.eye(d.p)).T

    def covariance():
        inv = np.linalg.inv(u)
        return XtX.quadratic_diagonal(d, inv @ inv.T)

    for t in (1, 4):
        XtX.options(threads=t)
        funcs = [covariance, lambda: XtX.quadratic_diagonal(d, factor=u),
                 lambda: run(d, u, t)[0], lambda: run(d, u, t, True)[0], lambda: structural(d,u,t)]
        ref = funcs[1]()
        _, count, groups = run(d, u, t, True)
        times = np.empty((5, len(funcs)))
        err = 0
        for rep, row in enumerate(times):
            for j in np.roll(np.arange(len(funcs)), rep):
                start = time.perf_counter()
                y = funcs[j]()
                row[j] = (time.perf_counter()-start)*1000
                err = max(err, np.max(abs(y-ref)/ref))
                np.testing.assert_allclose(y, ref, rtol=1e-9, atol=1e-13)
        print(formula,n,d.p,t,np.prod(sizes),count,groups,*np.round(np.median(times, axis=0),3),
              '%.2g'%err, sep=',', flush=True)


if __name__ == '__main__':
    if sys.argv[2:] == ['reuse']:
        reuse()
        sys.exit()
    if len(sys.argv) > 2:
        stress() if sys.argv[2] == 'stress' else memory(sys.argv[2])
        sys.exit()
    print('formula,n,p,workers,possible,solved,observed,cov_ms,solve_ms,local_ms,qr_ms,structural_ms,max_rel')
    for args in [(100000,[64],'x*g'),(100000,[64,8],'x*g+h'),(2000,[64,8],'x*g+h'),
                 (100000,[32,32],'x*g+y*h'),(100000,[16,16,16],'g+h+j'),
                 (100000,[32]*4,'x*g+h+j+k'),(10000,[64]*4,'x*g+h+j+k'),
                 (100000,[8,8,8],'g*h+j+i+x:y'),(100000,[16,16],'i*g+flag+h'),
                 (100000,[],'x+y+i')]:
        bench(*args)
