"""18xk. Isolated lowering for exactly the finite-double benchmark below."""
import csv, operator, sys, time, tracemalloc
from statistics import median
import numpy as np
from scipy.special import expit
import XtX
from XtX import _core, _plan as pl, _graph as graph

base = pl.record
def trial(values, name, fun, args, kw, scan, refs):
    if fun is operator.matmul:
        a, b = args
        x = pl._transposed_input(a)
        if pl._matrix(x) and isinstance(b, graph._Node):
            return [pl.KIND['cross'],1,2,values.matrix(x),b.number],None
    if fun is operator.mul:
        a,b=args
        x = pl._input(b)
        if pl._matrix(x) and a.fun is operator.getitem:
            assert a.args[1] == (slice(None),None)
            return [pl.KIND['multiply'],0,2,a.number,values.matrix(x)],None
    return base(values,name,fun,args,kw,scan,refs)

tile,plan,run = _core.tile_expr, graph.Scope._plan, graph._Node.run
def traced(*args):
    z = tile(*args)
    calls.append('accept' if z is not None else 'decline')
    return z
def spy(*args):
    z=plan(*args)
    calls.append('+'.join(op for op,_ in z[1]))
    return z
def host(node,*args):
    z=run(node,*args)
    if getattr(node.value,'shape',None)==x.shape and node.fun is operator.mul:
        calls.append('weighted')
    return z

def compute(mode):
    if mode=='eager':
        m=expit(x@b)
        w=m*(1-m)
        return dict(mu=m,g=x.T@(y-m),H=x.T@(w[:,None]*x))
    pl.record = trial if mode=='trial' else base
    with XtX.design_fuse() as out:
        a=d if mode in ('design','explicit') else out.input(x)
        m=expit(a@b)
        w=m*(1-m)
        out.output(mu=m,g=a.T@(y-m),H=a.crossprod(weights=w) if mode=='explicit' else a.T@(w[:,None]*a))
    return out

rng=np.random.default_rng(18)
write=csv.writer(sys.stdout,lineterminator='\n').writerow
write(['n','p','order','threads','mode','ms','peak_KiB','observed'])
for n,p in [(1000,8),(100000,8),(20000,32),(20000,128),(4000,512)]:
    A=rng.standard_normal((n,p))
    b=rng.standard_normal(p)/np.sqrt(p)
    y=rng.binomial(1,.5,n).astype(float)
    for order in 'CF':
        x=np.array(A,order=order)
        d=XtX.from_array(x)
        for threads in (1,4):
            XtX.options(threads=threads)
            ref=compute('eager')
            modes=['eager','plain','trial','design','explicit']
            times={m:[] for m in modes}
            details={}
            for mode in modes:
                calls=[]
                _core.tile_expr,graph.Scope._plan,graph._Node.run=traced,spy,host
                z=compute(mode)
                _core.tile_expr,graph.Scope._plan,graph._Node.run=tile,plan,run
                for k in ref:
                    np.testing.assert_allclose(ref[k],z[k],atol=2e-8,rtol=1e-9)
                tracemalloc.start()
                z=compute(mode)
                peak=tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
                details[mode]=[round(peak/1024,1),'|'.join(calls)]
            for it in range(9):
                for mode in rng.permutation(modes):
                    t=time.perf_counter_ns()
                    compute(mode)
                    times[mode].append((time.perf_counter_ns()-t)/1e6)
            for m in modes:
                write([n,p,order,threads,m,round(median(times[m]),4),*details[m]])
            sys.stdout.flush()
