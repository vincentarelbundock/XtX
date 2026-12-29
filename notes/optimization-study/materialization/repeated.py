from run import *
from XtX import _remote_columns as rc
from dataclasses import replace
orig=rc._render_nodes
def baseline(source,nodes,required=None):
    return orig(source,[replace(nd,shared_input=None) for nd in nodes],required)
def query(d,g):
    with XtX.design_fuse() as out:
        p=d@np.arange(d.p)
        m=g@((g.T@p)/g.counts)
        out.output(gram=(p-m).T@p)
    return d._log[-1].replace("xtx_relation","d")
def setup(con,n):
    con.execute(f"CREATE TABLE d AS SELECT (i//10)::int g,(i%200)::varchar f,sin(i/123.0) x,cos(i/234.0) z FROM range({n}) t(i)")
    d=model_matrix("~0+x+z+f",con.table("d"),materializer=XtX.FormulaicMaterializer)
    return d,XtX.design_groups(d,"g")
plans=[]
with duckdb.connect(config={"threads":4,"memory_limit":"1GB"}) as con:
    d,g=setup(con,1000)
    for fn in [baseline,orig]:
        rc._render_nodes=fn
        plans.append(query(d,g))
    print(duckdb.__version__,[q.count("LEFT JOIN") for q in plans],flush=True)
for p in plans:
    with duckdb.connect(config={"threads":4,"memory_limit":"1GB"}) as con:
        setup(con,1000000)
        print(run(con,[p],True),flush=True)
with duckdb.connect(config={"threads":4,"memory_limit":"1GB"}) as con:
    setup(con,1000000)
    ts=[[],[]]
    for i in range(12):
        for j in [i%2,1-i%2]:
            v,t,_,_=run(con,[plans[j]])
            if not i and not j:ref=v
            else: np.testing.assert_allclose(v,ref,rtol=1e-10)
            if i>1:ts[j].append(round(t*1000,2))
    print([statistics.median(x) for x in ts],ts,flush=True)
