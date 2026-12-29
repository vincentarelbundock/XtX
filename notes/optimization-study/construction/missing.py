import duckdb, XtX, inspect, sys, random, time, re
from XtX import _formulaic as F
from XtX import _remote as M
import numpy as np
from formulaic import model_matrix
n=int(sys.argv[1])
con=duckdb.connect()
con.execute('set threads=8')
con.execute("select setseed(0.42)")
con.execute(f"create table d as select *,2*x-z+random()+(worker%11)*0.1 as y from (select (i%{n//20})::int as worker, case when i%17=0 then NULL else random() end as x, random() as z from range({n}) t(i))")
kw_cache=[r[0] for r in con.execute('SELECT keyword_name FROM duckdb_keywords()').fetchall()]
src=inspect.getsource(M.remote_design)
def maker(mode):
    if mode=='base': return M.remote_design
    code=re.sub('    n = int\\(run.*','    n = 1',src)
    if mode=='lazy':code=re.sub('    kw = None if database else .*','    kw = kw_cache',code)
    ns=dict(vars(M),kw_cache=kw_cache)
    exec(code,ns)
    return ns['remote_design']
methods={name:maker(name) for name in ['base','nocount','lazy']}
def run(mode):
    F.remote_design=methods[mode]
    t=time.perf_counter()
    d=model_matrix('~x+z',con,materializer=XtX.FormulaicMaterializer,materializer_params={'table':'d'})
    y=d.column('y')
    t1=time.perf_counter()
    with XtX.design_fuse() as out:
        Z=XtX.column_stack([d,y])
        out.output(S=Z.T@Z)
    S=out["S"]
    N=S[0,0]
    assert N>0
    b=np.linalg.solve(S[:3,:3],S[:3,3])
    se=np.sqrt(np.diag(np.linalg.inv(S[:3,:3]))*(S[3,3]-b@S[:3,3])/(N-3))
    t2=time.perf_counter()
    assert N==n-(n+16)//17
    return np.array([t1-t,t2-t])*1000,np.r_[N,b,se],d._log
tm={k:[] for k in methods}
random.seed(42)
for i in range(8):
    for k in (methods if not i else random.sample(list(methods),3)):
        times,est,log=run(k)
        if not i and k=='base': ref=est;sql=log[-1]
        np.testing.assert_allclose(est,ref,rtol=1e-8)
        def norm(s): return re.sub(r'__xtx_[a-z]+[0-9a-f]+','ident',s)
        assert norm(log[-1])==norm(sql)
        if not i: print(k,[s[:50] for s in log])
        else:tm[k].append(times)
for k,v in tm.items():print(k,np.median(v,axis=0))
