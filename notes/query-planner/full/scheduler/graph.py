"""Measure complete Python graphs using the current in-memory design."""
from time import perf_counter_ns
from resource import getrusage, RUSAGE_SELF
import sys
import os
import numpy as np
import pandas as pd
import XtX
from _frames import design_matrix


def build(kind,n):
    rng = np.random.default_rng(713)
    def factor(k):
        return pd.Categorical(rng.permutation(np.arange(n)%k))
    if kind in ("dense","wide"):
        x = rng.normal(size=(n,128 if kind == "dense" else 512))
        d = XtX.from_array(np.asfortranarray(x))
    elif kind in ("tiny","slope"):
        k = 4 if kind == "tiny" else 32
        d = design_matrix("~ x*f", pd.DataFrame(dict(x=rng.normal(size=n), f=factor(k))))
    elif kind == "numeric":
        df = {f"x{i}": rng.normal(size=n) if i%3 == 0 else
              rng.integers(8,size=n) if i%3 == 1 else rng.random(n) > .25 for i in range(15)}
        d = design_matrix("~ "+"+".join(df),pd.DataFrame(df))
    elif kind == "crossed":
        d = design_matrix("~ x*f*g",pd.DataFrame(dict(x=rng.normal(size=n),f=factor(8),g=factor(8))))
    elif kind == "factors":
        df = {f"f{i}":factor(32) for i in range(8)}
        d = design_matrix("~ "+"+".join(df),pd.DataFrame(df))
    elif kind == "hybrid":
        df = {f"x{i}":rng.normal(size=n) for i in range(32)}
        df["f"] = factor(32)
        d = design_matrix("~ "+"+".join(df),pd.DataFrame(df))
    else:
        raise ValueError(kind)
    p = d.p
    x = np.asarray(d)
    ref = x.T @ x
    w = rng.uniform(-1,1,size=n)
    ref_w = x.T @ (w[:,None]*x)
    near = np.arange(2,min(p-1,10),dtype=np.int32)
    a,b = rng.integers(p,size=(2,4*p),dtype=np.int32)
    # Include whole cached axes, repeated transposes, self entries and duplicates.
    axes = np.array([1,2,1])
    a[:4] = [1,2,0,0]
    b[:4] = [2,1,0,0]

    def case(which, threads):
        XtX.options(threads=threads)
        def requested(g):
            if which == "full": return g
            if which == "diag": return np.diag(g)
            if which == "near": return g[near,near+1]
            if which == "random": return g[a,b]
            if which == "diag_near": return (np.diag(g),g[near,near+1])
            if which == "diag_random" or which == "weighted": return (np.diag(g),g[a,b])
            if which == "overlap": return (np.diag(g),g[a,b],g.T[b,a],g[:,axes],g[axes,:])
            if which == "full_live": return (g,np.diag(g),g[a,b])
            if which == "invalid": return (np.diag(g),g[[0,p],[0,1]])
            raise ValueError(which)
        def run(trace=False):
            with XtX.design_fuse() as f:
                g = d.crossprod(weights=w) if which == "weighted" else d.T @ d
                value = requested(g)
                if trace:
                    return "+".join(s for s,_ in f._plan(f._state(value))[1])
                return f.compute(value)
        plan = run(trace=True)
        if which == "invalid":
            def invalid():
                try:
                    run()
                except IndexError:
                    return
                raise RuntimeError("Invalid coordinate was accepted")
            invalid()
            return invalid,plan
        target = requested(ref_w if which == "weighted" else ref)
        result = run()
        if isinstance(target,tuple):
            assert len(result) == len(target)
        else:
            result,target = [result],[target]
        for got, want in zip(result,target):
            assert got.shape == want.shape
            np.testing.assert_allclose(got,want,atol=2e-9,rtol=1e-10)
        run()
        return run,plan
    return p,case


if os.environ.get("RSS"):
    import ctypes as ct
    import gc
    lib = ct.CDLL(os.environ["RSS"])
    lib.begin_rss.restype = lib.end_rss.restype = None
    rss = (ct.c_double*2)()

for line in sys.stdin:
    command, *arg = line.split()
    if command == "build":
        p, case = build(arg[0], int(arg[1]))
        print(p,flush=True)
    elif command == "case":
        run,plan = case(arg[0],int(arg[1]))
        print(plan,flush=True)
    elif command == "memory":
        gc.collect()
        lib.begin_rss()
        result = run()
        lib.end_rss(rss)
        del result
        print(*rss,flush=True)
    else:
        k = int(command)
        f0 = getrusage(RUSAGE_SELF).ru_minflt
        t0 = perf_counter_ns()
        for _ in range(k):
            run()
        elapsed = (perf_counter_ns()-t0)*1e-6/k
        print(elapsed,(getrusage(RUSAGE_SELF).ru_minflt-f0)/k,flush=True)
