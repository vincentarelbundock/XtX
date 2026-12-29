from run import *
n=int(sys.argv[1]);count=int(sys.argv[2])
with duckdb.connect(config={"threads":4,"memory_limit":"1GB"}) as con:
    ref,q=current(*setup(1000,con),count)
for mode in ('main','narrow','temp'):
    with duckdb.connect(config={"threads":4,"memory_limit":"1GB"}) as con:
        setup(n,con)
        a,t,m,s=run(con,plan(q,mode),True)
        print(mode,round(t,3),round(m/1e6,1),round(s/1e6,1),a,flush=True)
