"""Isolated model of operand adaptation for the three expressions in #38."""
import csv, ctypes as ct, gc, sys, time
from statistics import median
import numpy as np
import XtX
from XtX._graph import Scope, _Node

class Trial(Scope):
    def adapt(self, x):
        if not isinstance(x, _Node) or x.name != "input":
            return None
        a = x.args[0]
        if (type(a) is not np.ndarray or a.dtype != np.float64 or a.ndim != 2
                or not a.flags.f_contiguous or not a.flags.aligned):
            return None
        if "_trial" not in vars(x):
            x._trial = XtX.from_array(a)
            assert x._trial._dense is a
        return x._trial

    def product(self, a, b):
        if isinstance(a, _Node) and a.name == "transpose":
            d = self.adapt(a.args[0])
            if d is not None:
                return super().product(d.T, d if b is a.args[0] else b)
        if isinstance(b, _Node) and b.name == "transpose":
            d = self.adapt(b.args[0])
            if d is not None:
                return super().product(a, d.T)
        d = self.adapt(a)
        return super().product(d if d is not None else a, b)

def benchmark(n,p,order,threads):
    XtX.options(threads=threads)
    rng=np.random.default_rng(38)
    a=np.array(rng.normal(size=(n,p)),order=order)
    v=np.asfortranarray(rng.normal(size=(p,p)))
    y=rng.normal(size=n)
    wrapped=XtX.from_array(a)
    def calculate(x):
        return [np.diag(x.T@x), x.T@y, np.diag(x@v@x.T)]
    ref=calculate(a)
    for mode in ["eager","input","wrapped","trial"]:
        def run(inspect=False):
            if mode=="eager":
                return calculate(a)
            with (Trial() if mode=="trial" else Scope()) as f:
                x=wrapped if mode=="wrapped" else f.input(a)
                z=calculate(x)
                if inspect:
                    start=time.perf_counter_ns()
                    plan=f._plan(f._state(z))[1]
                    return (time.perf_counter_ns()-start)/1e3, "+".join(s for s,_ in plan)
                return f.compute(z)
        for got, expected in zip(run(),ref):
            np.testing.assert_allclose(got,expected,atol=1e-8,rtol=1e-10)
        gc.collect()
        rss.begin_rss()
        vals=run()
        m=(ct.c_double*2)()
        rss.end_rss(m)
        plan,steps=0,"eager"
        if mode!="eager":
            runs=[run(True) for _ in range(15)]
            plan=median(t for t,_ in runs)
            steps=runs[0][1]
        t=[]
        for _ in range(7):
            start=time.perf_counter_ns()
            run()
            t.append((time.perf_counter_ns()-start)/1e6)
        out.writerow([n,p,order,threads,mode,round(median(t),4),round(plan,2),round(m[1],3),steps])
        sys.stdout.flush()

rss=ct.CDLL(sys.argv[1])
out=csv.writer(sys.stdout,lineterminator="\n")
out.writerow("n p order threads mode time_ms plan_us rise_MiB steps".split())
for t in [1,4]:
    for n,p in [(16,4),(3000,32),(32,1536),(384,384)]:
        for order in (["F","C"] if n==3000 else ["F"]):
            benchmark(n,p,order,t)
