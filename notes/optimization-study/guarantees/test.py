import duckdb,math,time,statistics as stats,re,random
from pathlib import Path
con=duckdb.connect(config={'threads':8});print(duckdb.__version__)
def sql(f):return Path(f+'.sql').read_text().strip()
def run(label,variants):
 for k,q in variants.items():Path(label+'_'+k+'.sql').write_text(q)
 def execute(k):
  t=time.perf_counter();r=con.execute(variants[k]).fetchone();delta=(time.perf_counter()-t)*1000
  return r,delta
 expect,_=execute('base');ms={k:[] for k in variants}
 for i in range(7):
  order=list(variants);random.Random(i).shuffle(order)
  for k in order:
   result,t=execute(k)
   assert len(result)==len(expect) and all(math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-8) for a,b in zip(result,expect)),(expect,result)
   if i:ms[k].append(round(t,2))
 for k,ts in ms.items():print(label,k,round(stats.median(ts),2),ts,flush=True)
con.execute('select setseed(.42)')
con.execute('create table d as select (i%500000)::int worker, random() x, random() z, random() y from range(10000000)t(i)')
g=sql('gram')
ng=re.sub(r'COUNT\(\*\) - COUNT\(CAST\(\(s\.__xtx_f\d+_[123]\) AS DOUBLE\)\)', '0',g)
assert ng.count('0 AS n')==3
run('gram',dict(base=g,nonnull=ng))
gr=sql('group')
ngr=re.sub(r'CASE WHEN COUNT\(\(\(s\.__xtx_p\d+_[123]\)\)\) = COUNT\(\*\) THEN (SUM\(CAST\(\(\(s\.__xtx_p\d+_[123]\)\) AS DOUBLE\)\)) END',r'\1',gr)
ngr=re.sub(r'CASE WHEN COUNT\(v[123] \* v[123]\) = COUNT\(\*\) THEN (COALESCE\(SUM\(v[123] \* v[123]\), 0\)) END',r'\1',ngr)
assert ngr.count('CASE WHEN COUNT')==5
run('group',dict(base=gr,nonnull=ngr))
h=sql('hc1')
nh=re.sub(r'CASE WHEN isfinite\((__xtx_v\d \* __xtx_v\d)\).*? END\), 0\) AS __xtx_m',r'\1 * __xtx_w), 0) AS __xtx_m',h)
assert nh.count('isfinite')==0 and nh.count('__xtx_m')==9
for table,expr in [('ints','cast(floor(x*1024) as int) as x, cast(floor(z*1024) as int) as z'),('bounded','cast(x as decimal(10,7)) AS x,cast(z as decimal(10,7)) AS z')]:
 con.execute(f'CREATE OR REPLACE TABLE src AS SELECT {expr},y FROM d')
 base=h.replace('FROM d','FROM src');fast=nh.replace('FROM d','FROM src')
 no_nan=lambda s:re.sub(r' AND NOT isnan\(CAST\(s\.[xz] AS DOUBLE\)\)','',s)
 run('hc1'+table,dict(base=base,no_nan_filter=no_nan(base),bounded_products=fast,both=no_nan(fast)))
print(con.execute("""select x, x*x*w as naive, x*(x*w) as alternate from (values (1e200::double,1e-200::double),(1e-200::double,1e200::double)) t(x,w)""").fetchall())
