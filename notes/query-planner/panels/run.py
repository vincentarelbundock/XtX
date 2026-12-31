import csv, ctypes, gc, os, sys, time
from statistics import median
import numpy as np
import XtX
from scipy.special import expit

rng = np.random.default_rng(512)
rss = ctypes.CDLL(sys.argv[1])
out = csv.writer(sys.stdout,lineterminator="\n")
out.writerow("operation n p order threads trial ms cpu_ms rise_MiB max_error".split())

def run(name,x,t,f):
    n,p = x.shape
    order = 'F' if x.flags.f_contiguous else 'C'
    XtX.options(threads=t)
    def select(mode):
        if mode: os.environ['PANEL_TRIAL']='1'
        else: os.environ.pop('PANEL_TRIAL',None)
    ts = [[],[]]
    cs = [[],[]]
    select(0)
    ref = f()
    mem = []
    errors = []
    for a in range(2):
        select(a)
        gc.collect()
        print(f"case,{name},{n},{p},{order},{t},{a}",file=sys.stderr,flush=True)
        os.environ['PANEL_LOG']='1'
        z=f()
        del os.environ['PANEL_LOG']
        for u,v in zip(z,ref):
            np.testing.assert_allclose(u,v,atol=1e-8,rtol=1e-10)
        errors.append(max(np.max(np.abs(u-v)) for u,v in zip(z,ref)))
        if name in ('gram','weighted','hessian'): np.testing.assert_array_equal(z[-1],z[-1].T)
        del z
        m=(ctypes.c_double*2)()
        rss.begin_rss()
        z=f()
        rss.end_rss(m)
        mem.append(m[1])
        del z
    for j in range(6):
        for a in (j%2,1-j%2):
            select(a)
            c=time.process_time_ns()
            start=time.perf_counter_ns()
            z=f()
            ts[a].append((time.perf_counter_ns()-start)/1e6)
            cs[a].append((time.process_time_ns()-c)/1e6)
            del z
    for a in (0,1):
        out.writerow([name,n,p,order,t,a,round(median(ts[a]),4),round(median(cs[a]),4),round(mem[a],3),errors[a]])
    sys.stdout.flush()

def panel():
    with XtX.design_fuse() as f:
        a=f.input(x)
        f.output(d=np.diag(a.T@a),g=a.T@y)
    return f['d'],f['g']

def expr():
    with XtX.design_fuse() as f:
        a=d@b
        m=expit(a)
        f.output(g=d.T@(y-m),h=d.crossprod(weights=m*(1-m)))
    return f['g'],f['h']

for n,p in [(65536,8),(20000,128),(4097,511),(512,2049),(19,65537)]:
    for order in 'CF':
        x=np.array(rng.normal(size=(n,p)),order=order)
        y=rng.normal(size=n)
        b=rng.normal(size=p)/p**.5
        if p<1024:
            v=rng.normal(size=(p,p))
            d=XtX.from_array(x)
        for t in (1,4):
            run('panel',x,t,panel)
            if p<1024:
                run('quad',x,t,lambda:(XtX._core.dense_quad(x,v,t),))
                run('hessian',x,t,expr)
for n,p in [(2048,511),(2048,512),(2048,513),(2048,897),(4097,1025)]:
    x=rng.normal(size=(p,n)).T
    d=XtX.from_blocks([dict(names=[f"x{i}" for i in range(p)],values=list(x.T))],n=n)
    w=rng.uniform(size=n)
    y=np.asfortranarray(rng.normal(size=(n,619)))
    for t in (1,4):
        run('gram',x,t,lambda:(d.crossprod(),))
        run('weighted',x,t,lambda:(d.crossprod(weights=w),))
        run('response',x,t,lambda:(d.T@y,))
