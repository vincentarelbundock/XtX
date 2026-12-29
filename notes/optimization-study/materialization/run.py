from m import *
import time,re,sys,json,statistics
def parts(q):
    pre,q=q.replace("xtx_relation","d").split("WITH ",1)
    ctes=[]
    while q.startswith("__xtx_grp"):
        name,q=q.split(" AS (",1)
        depth=1
        for i,c in enumerate(q):
            depth+=(c=="(")-(c==")")
            if depth==0:break
        ctes.append((name,q[:i]))
        q=q[i+1:].lstrip(", ")
    return ctes,pre,q
def plan(q,mode):
    nodes,pre,end=parts(q)
    if mode=='main': return [q.replace("xtx_relation","d")]
    nodes=[(n,s.replace("SELECT s.*,","SELECT s.g,s.h,s.x,s.z,",1)) for n,s in nodes]
    if mode=='narrow':
        return [pre+"WITH "+", ".join(n+" AS ("+s+")" for n,s in nodes)+" "+end]
    out=[]
    last=None
    for n,s in nodes:
        out.append("CREATE TEMP TABLE "+n+" AS "+s)
        if last:out.append("DROP TABLE "+last)
        last=n
    return out+[pre+end,"DROP TABLE "+last]
def run(con,p,prof=False):
    mem=0;temp=0
    if prof:con.execute("SET enable_profiling='json'");con.execute("SET profiling_output='prof.json'")
    start=time.perf_counter()
    for sql in p:
        rows=con.execute(sql).fetchall();row=rows[0] if rows else ()
        if sql.startswith("SELECT"): result=np.array(row[:3])
        if prof and not sql.startswith("DROP"):
            j=json.load(open('prof.json'))
            mem=max(mem,j['system']['peak_buffer_memory'])
            temp=max(temp,j['system']['peak_temp_dir_size'])
    elapsed=time.perf_counter()-start
    if prof:con.execute('PRAGMA disable_profiling')
    return result,elapsed,mem,temp
if __name__=='__main__':
    n=int(sys.argv[1])
    print("duckdb",duckdb.__version__,"rows",n)
    with duckdb.connect(config={"threads":4,"memory_limit":"1GB"}) as con:
        d,g,h=setup(n,con)
        for count in map(int,sys.argv[2:]):
            ref,q=current(d,g,h,count)
            ref=ref[np.triu_indices(2)]
            plans={k:plan(q,k) for k in ('main','narrow','temp')}
            runs={k:[] for k in plans}
            print('sweeps',count,flush=True)
            for i in range(4):
                for k in list(plans)[i%3:]+list(plans)[:i%3]:
                    a,t,*_=run(con,plans[k])
                    np.testing.assert_allclose(a,ref,rtol=1e-9,atol=1e-8)
                    if i:runs[k].append(round(t*1000,2))
            for k,ts in runs.items():
                print(k,len(plans[k]),statistics.median(ts),ts,flush=True)
