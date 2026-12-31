import csv, sys, time
from statistics import median
import XtX, numpy as np
from XtX import _core
from XtX._graph import Scope

writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow("n p order mode us".split())
XtX.options(threads=1)
for n,p in ((16,4),(32768,32),(128,768),(384,384)):
    for order in ("F","C"):
        a=np.array(np.random.default_rng(38).normal(size=(n,p)),order=order)
        d=XtX.from_array(a)
        target=np.empty((p,p))
        def capture():
            with Scope() as f:
                x=f.input(a)
                return x.T @ x
        def graph(wrapped):
            with Scope() as f:
                x=d if wrapped else f.input(a)
                f.output(g=x.T @ x)
            return f["g"]
        with Scope() as f:
            x=f.input(a)
            g=x.T@x
            state=f._state(g)
            def plan(): return f._plan(state)
            plan_times=[]
            for _ in range(9):
                start=time.perf_counter_ns()
                for j in range(30): plan()
                plan_times.append((time.perf_counter_ns()-start)/30000)
            writer.writerow([n,p,order,"plan",round(median(plan_times),3)])
        ref=a.T@a
        for z in [d.crossprod(),graph(True),graph(False),np.matmul(a.T,a,out=target)]:
            np.testing.assert_allclose(ref,z,atol=1e-8,rtol=1e-10)
        funcs={"capture":capture,"validate":lambda:_core.safe_product(a),
               "alloc":lambda:np.empty((p,p)),
               "kernel":lambda:np.matmul(a.T,a,out=target),
               "eager":lambda:a.T@a,"input":lambda:graph(False),
               "wrapped":lambda:d.crossprod(),"wrapped_block":lambda:graph(True)}
        rng=np.random.default_rng(38)
        times={k:[] for k in funcs}
        for _ in range(9):
            for key in rng.permutation(list(funcs)):
                reps=30 if key in ("capture","alloc") or n==16 else 1
                fn=funcs[key]
                start=time.perf_counter_ns()
                for i in range(reps): fn()
                times[key].append((time.perf_counter_ns()-start)/1000/reps)
        for key,v in times.items(): writer.writerow([n,p,order,key,round(median(v),3)])
