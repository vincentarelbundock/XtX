import csv, os, resource, sys, time
from statistics import median
import pandas as pd
import numpy as np
import XtX
from XtX import _core
from XtX._design import quadratic_diagonal
from _frames import design_matrix
rng=np.random.default_rng(7141)
writer=csv.writer(sys.stdout,lineterminator="\n")
writer.writerow("kind n p subset t sparse cold_us rows_us table_us observed_us current_us rss_kib max_diff".split())
def draw(k,n,p):
    def factor(levels):
        a=np.arange(n)%levels
        rng.shuffle(a)
        return pd.Categorical(a)
    df=pd.DataFrame(dict(x=rng.normal(size=n),u=rng.integers(-3,4,size=n),b=rng.random(n)<.5))
    if k=="slope":
        df["f"]=factor(p//2)
        form="~x*f"
    elif k=="cross":
        df["f"]=factor(8)
        df["g"]=factor(p//8)
        form="~f*g"
    elif k=="independent":
        df["f"]=factor(p//2)
        df["g"]=factor(p-p//2+1)
        form="~f+g"
    elif k=="repeat":
        df["f"]=factor(p//2)
        df["g"]=pd.Categorical(np.asarray(df["f"],dtype=int),categories=range(p-p//2+1))
        form="~f+g"
    elif k=="factor":
        df["f"]=factor(p)
        form="~f"
    elif k=="mixed":
        df["f"]=factor(p-3)
        form="~f+x+u+b"
    elif k=="nine":
        df["f"]=factor(p-9)
        for j in range(6):
            df["a"+str(j)]=rng.normal(size=n)
        form="~"+"+".join(df.columns)
    return design_matrix(form,df)
def choose(d,route):
    os.environ.pop("TEST_OBSERVED",None)
    if route=="observed":os.environ["TEST_OBSERVED"]="1"
    if route=="current":
        d._cache.pop("quad_sparse",None)
    else:d._cache["quad_sparse"]=route=="rows"
def run(k,D,t,V,subset):
    XtX.options(threads=t)
    d=D[::5] if subset else D
    p=d.p
    def q():
        return quadratic_diagonal(d,V)
    choose(d,"current")
    start=time.perf_counter_ns()
    current=q()
    cold=(time.perf_counter_ns()-start)/1000
    sparse=bool(d._cache["quad_sparse"])
    modes=["rows","table","observed","current"]
    out=[]
    for m in modes:
        choose(d,m)
        out.append(q())
    assert out[1].tobytes()==out[2].tobytes()
    assert current.tobytes()==out[0 if sparse else 1].tobytes()
    sample=np.linspace(0,d.n-1,64,dtype=int)
    X=np.asarray(d[sample])
    ref=np.sum((X@V)*X,axis=1)
    for y in out:np.testing.assert_allclose(y[sample],ref,rtol=1e-10,atol=1e-10)
    times={m:[] for m in modes}
    for _ in range(5):
        for m in rng.permutation(modes):
            choose(d,m)
            if m=="current":d._cache["quad_sparse"]=sparse
            start=time.perf_counter_ns()
            q()
            times[m].append((time.perf_counter_ns()-start)/1000)
    writer.writerow([k,d.n,p,int(subset),t,int(sparse),round(cold,2)]+[round(median(times[m]),2) for m in modes]+
        [resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,np.max(np.abs(out[1]-out[0]))])
    sys.stdout.flush()
    if subset:
        M=rng.normal(size=(p,p))
        M[0,1]=1e22
        M[1,0]=-1e22
        V=np.asfortranarray(M)
        choose(d,"table")
        old=q()
        choose(d,"observed")
        assert q().tobytes()==old.tobytes()
for k in ("independent","repeat","cross","slope","mixed","nine","factor"):
    for n,p in [(65536,128),(400000,512)]+([] if k in ("cross","slope") else [(4096,127),(4096,129),(65536,127),(65536,129)]):
        d=draw(k,n,p)
        assert d.structured and d.p==p,(k,n,d.p,p)
        A=rng.normal(size=(p,p))
        V=np.asfortranarray(A+A.T)
        for t in (1,4):
            for subset in (False,True):
                run(k,d,t,V,subset)
