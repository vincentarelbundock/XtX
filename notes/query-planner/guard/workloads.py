import sys, os, time, gc, csv, ctypes, statistics
from pathlib import Path
sys.meta_path[:] = [f for f in sys.meta_path if type(f).__name__ != 'MesonpyMetaFinder']
root, build, threads, dest = sys.argv[1:5]
pkg = Path(root)/build/'python/src'
sys.path.insert(0,str(pkg))
import numpy as np, pandas as pd
import XtX as xt
from XtX import _graph
from formulaic import model_matrix
assert str(xt._core.__file__).startswith(str(pkg)),xt._core.__file__
xt.options(threads=int(threads))
mem = ctypes.CDLL(root+'/rss.so')
clock = time.perf_counter_ns
cases = {
 'outside': 'D.T@y,D@b',
 'outside_diag': 'xt.gram_diagonal(D,weights=w)',
 'unsupported': 'np.max(D@b),np.min(D@c),np.std(y-D@b)',
 'matrix_rhs': 'D.T@Y,D.T@Z',
 'partial': 'D.T@y,D.T@Y,D.sum(),xt.gram_diagonal(D,weights=w)',
 'gram_pair': 'D.crossprod(),D.T@y',
 'weighted_pair': 'D.crossprod(weights=w),D.T@(w*y)',
 'quadratic': 'D@b,xt.quadratic_diagonal(D,V),D.T@y',
 'groups': 'xt.design_statistic(D,"sum",by=g),xt.design_statistic(D,"mean",by=g)',
 'factor': 'F.T@y,F.T@z,xt.gram_diagonal(F,weights=w),F.sum()',
 'factor_pair': 'F.crossprod(),F.T@y',
 'factor_groups': 'xt.design_statistic(F,"sum",by=g),F.T@y',
 'designs': 'D.T@y,E.T@z,D@b,E@c',
 'coefficients': 'D@b,D@c,D.T@y,D.sum()',
 'keep': 'e,D.T@(w*e),np.sum(e*e),D.sum()',
 'row_program': 'D.T@(w*e),np.sum(e*e)',
 'nan_tail': 'D.T@bad,D.sum(),xt.gram_diagonal(D,weights=w)',
 'extreme_tail': 'D.T@big,D.sum(),xt.gram_diagonal(D,weights=w)',
 'numeric': 'N.T@y,N.T@z,N.sum(),xt.gram_diagonal(N,weights=w)',
 'integer': 'I.T@y,I.T@z,I.sum(),xt.gram_diagonal(I,weights=w)',
 'panel': 'D.T@y,D.T@z,D.sum(),xt.gram_diagonal(D,weights=w)',
 'full_and_diag': 'A,np.diag(A)',
 'diag': 'np.diag(D.crossprod()),D.T@y',
 'complex': ','.join(f'np.max((D@b)+{j}.)' for j in range(80)),
 'many_rhs': ','.join(f'D.T@(y+{j}.)' for j in range(48)),
 'many_partial': 'D.T@Y,'+','.join(f'D.T@(y+{j}.)' for j in range(48))
}
def setup(n,p):
    r=np.random.default_rng(121)
    a=r.normal(size=(n,p))
    D=xt.from_array(np.asfortranarray(a))
    E=xt.from_array(np.asfortranarray(a[:,::-1]))
    y,z,w=r.normal(size=(3,n))
    b,c=r.normal(size=(2,p))
    g=np.arange(n)%37
    bad=y.copy(); bad[-1]=np.nan
    big=y.copy(); big[-1]=1.e135
    Y,Z=r.normal(size=(2,n,5)); V=np.eye(p)
    def formula(expr, data):
        return model_matrix(expr,pd.DataFrame(data),materializer=xt.FormulaicMaterializer)
    F=formula('~ f*x + h*i + flag',dict(f=pd.Categorical(g),h=pd.Categorical(np.arange(n)%11),x=y,
              i=r.integers(0,10,n),flag=np.arange(n)%2==0))
    N=formula('~ 0 + '+' + '.join('x'+str(j) for j in range(p)),{'x'+str(j):a[:,j] for j in range(p)})
    I=formula('~ 0 + '+' + '.join('x'+str(j) for j in range(p)),{'x'+str(j):r.integers(0,8,n) for j in range(p)})
    return {**globals(),**locals()}
def make(key,expr,env):
    stmt = 'def run():\n'
    if key.startswith('outside'): stmt+=' return ('+expr+',)\n'
    else:
        stmt+=' with xt.design_fuse() as f:\n'
        if key in ('keep','row_program'): stmt+='  e=y-D@b\n'
        if key=='full_and_diag': stmt+='  A=D.crossprod()\n'
        stmt+='  f.output(results=('+expr+',))\n return f["results"]\n'
    exec(stmt,env)
    return env['run']
def measure(f):
    f()
    t=clock(); f(); unit=clock()-t
    reps=max(1,min(20,int(1500000/max(1,unit))))
    times=[]
    for _ in range(7):
        t=clock()
        for j in range(reps): f()
        times.append((clock()-t)/reps/1e6)
    gc.collect()
    mem.begin_rss()
    ans=f()
    rss=(ctypes.c_double*2)()
    mem.end_rss(rss)
    vals=[np.asarray(v,dtype=float) for v in ans]
    check=':'.join(f'{np.nansum(v):.8g}/{np.isnan(v).sum()}/{v.size}' for v in vals)
    del ans,vals
    timings=[[],[]]; passes=[]; steps=[]
    def wrap(func,k):
        def call(*args,**kwargs):
            t=clock(); result=func(*args,**kwargs); timings[k][-1]+=clock()-t
            if k==0:
                passes[-1]+=1
                steps.extend(s for s,_ in result[1])
            return result
        return call
    orig=_graph.Scope._plan,_graph.Scope.add
    _graph.Scope._plan,_graph.Scope.add=wrap(orig[0],0),wrap(orig[1],1)
    for _ in range(5):
        passes.append(0); steps.clear()
        for a in timings: a.append(0)
        f()
    _graph.Scope._plan,_graph.Scope.add=orig
    return [statistics.median(times), *[statistics.median(a)/1e3 for a in timings], *rss, passes[-1],
            '+'.join(dict.fromkeys(steps)),check]
def run(cases):
    with open(dest,'w') as fd:
        out=csv.writer(fd);out.writerow('host build threads n p case ms plan_us record_us peak_mb rise_mb passes steps check'.split())
        for n,p in [(503,8),(100003,16),(30003,64)]:
            if os.getenv('SHAPE') and str(n)!=os.getenv('SHAPE'):continue
            env=setup(n,p)
            for key,expr in cases.items():
                if os.getenv('ONLY') and key not in os.getenv('ONLY').split(','):continue
                if n>503 and key in ('complex','many_rhs','many_partial') and n!=30003:continue
                out.writerow(['py',build,threads,n,p,key,*measure(make(key,expr,env))]);fd.flush()
            del env
            gc.collect()

if __name__ == "__main__":
    run(cases)
