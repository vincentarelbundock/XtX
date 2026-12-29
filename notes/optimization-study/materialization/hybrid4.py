from run import *
def hybrid(q):
    nodes,pre,end=parts(q)
    nodes=[(n,s.replace("SELECT s.*,","SELECT s.g,s.h,s.x,s.z,",1)) for n,s in nodes]
    out=[]; last=None; pending=[]
    for i,(n,s) in enumerate(nodes,1):
        if i%4:pending.append(n+' AS ('+s+')')
        else:
            out.append(f'CREATE TEMP TABLE {n} AS WITH '+', '.join(pending)+' '+s)
            pending=[]
            if last:out.append('DROP TABLE '+last)
            last=n
    return out+[pre+"WITH "+', '.join(pending)+' '+end,"DROP TABLE "+last]
with duckdb.connect(config={"threads":4,"memory_limit":"1GB"}) as con:q=current(*setup(1000,con),12)[1]
for mode in ['main','hybrid']:
  with duckdb.connect(config={"threads":4,"memory_limit":"256MB"}) as con:
    setup(1000000,con)
    p=hybrid(q) if mode=='hybrid' else plan(q,mode)
    try:
        ts=[]
        for i in range(4):
            a,t,m,s=run(con,p,i==0)
            if mode=='main': ref=a
            else: np.testing.assert_allclose(a,ref,rtol=1e-9,atol=1e-8)
            if i==0: print(mode,len(p),round(m/1e6,1),round(s/1e6,1),a,flush=True)
            else:ts.append(round(t*1000,2))
        print(mode,ts,flush=True)
    except Exception as e:print(mode,str(e)[:100])
