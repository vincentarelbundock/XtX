"""Worker for run.py. Construct and execute a fresh graph in every timed call."""
import sys
import resource
import time
from unittest.mock import patch
import numpy as np
import pandas as pd
import XtX
from XtX import _plan
from _frames import design_matrix


def make(n, p, qa, qb, mode, weighted, threads, state):
    XtX.options(threads=threads)
    rng = np.random.default_rng(142)
    data = pd.DataFrame(dict(x=rng.normal(size=n), f=pd.Categorical(np.arange(n) % (p//2))))
    d = design_matrix("~ x * f", data)
    assert d.p == p
    a, b = [rng.normal(size=(p, q)) for q in (qa, qb)]
    w = rng.uniform(-1, 1, size=n) if weighted else np.ones(n)
    if state == "decline":
        w[-1] = 1e110

    def run():
        with XtX.design_fuse() as block:
            y = d @ a
            z = d @ b if qb else None
            if state != "late":
                block.compute((y,z) if qb else y)
            weight = block.input(w) if weighted else None
            wy = weight[:, None] * y if weighted else y
            block.output(g=d.crossprod(weights=weight), a=d.T @ wy)
            if qb:
                wz = weight[:, None] * z if weighted else z
                block.output(b=d.T @ wz)
            if mode != "none":
                block.output(u=y.T @ wy)
            if qb and mode == "all":
                block.output(v=z.T @ wz)
        return block

    events = []
    gram = _plan.gram

    def observe(ids, get):
        result = gram(ids, get)
        events.append((sum(ids[5::3]), result is None))
        return result

    with patch.object(_plan, "gram", observe):
        got = run()
    x = np.asarray(d)
    y, z = x @ a, x @ b
    expected = dict(g=x.T @ (w[:,None] * x), a=x.T @ (w[:,None] * y))
    if qb:
        expected["b"] = x.T @ (w[:,None] * z)
    if mode != "none":
        expected["u"] = y.T @ (w[:,None] * y)
    if qb and mode == "all":
        expected["v"] = z.T @ (w[:,None] * z)
    assert set(got.keys()) == set(expected)
    for key, ref in expected.items():
        assert ref.shape == got[key].shape
        np.testing.assert_allclose(got[key], ref, rtol=1e-10, atol=2e-9)
    run()
    return run, len(events), sum(x for x, _ in events), sum(d for _, d in events)


for line in sys.stdin:
    if line.startswith("case"):
        _, n,p,qa,qb,mode,w,t,state = line.split()
        run, calls, own, decline = make(int(n), int(p), int(qa), int(qb), mode, int(w), int(t), state)
        print(calls, own, decline, flush=True)
    else:
        count = int(line)
        faults = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
        start = time.perf_counter_ns()
        for _ in range(count):
            run()
        ms = (time.perf_counter_ns() - start) / (1e6 * count)
        print(ms, (resource.getrusage(resource.RUSAGE_SELF).ru_minflt - faults) / count, flush=True)
