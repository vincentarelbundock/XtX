# Re-use the first moment query to certify pairwise products before the weighted scan.
import duckdb,math,time,statistics as stats,re,random
from pathlib import Path
con=duckdb.connect(config={'threads':8}); print(duckdb.__version__)
def sql(f):return Path(f+'.sql').read_text().strip()
g=sql('gram')
h=sql('hc1')
nh=re.sub(r'CASE WHEN isfinite\((__xtx_v\d \* __xtx_v\d)\).*? END\), 0\) AS __xtx_m',r'\1 * __xtx_w), 0) AS __xtx_m',h)
assert nh.count('isfinite')==0 and nh.count('__xtx_m')==9
# NULL and NaN rows filtered by design. Restricted to a stable snapshot.
preds = [f's.{v}=0 OR abs(s.{v}) BETWEEN 1e-150 AND 1e150' for v in ('x','z')]
bg=g.replace(' AS n4 FROM',' AS n4, BOOL_AND((' + ') AND ('.join(preds) + ')) FROM')
Path('runtime_gram.sql').write_text(bg)
con.execute('select setseed(.42)')
con.execute('create table d as select random() x, random() z, random() y from range(10000000)t(i)')
ts={v:[] for v in ['normal','adaptive']}
for i in range(9):
 for k in (['normal','adaptive'] if i%2 else ['adaptive','normal']):
  t=time.perf_counter()
  first=con.execute(bg if k=='adaptive' else g).fetchone()
  safe=k=='adaptive' and first[-1]
  t1=time.perf_counter()
  second=con.execute(nh if safe else h).fetchone()
  t2=time.perf_counter()
  r=first[:14]+second
  if i==0 and k=='adaptive': reference=r
  assert all(math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-8) for a,b in zip(r,reference))
  assert safe==(k=='adaptive')
  if i:ts[k].append(tuple(round(1000*x,2) for x in (t1-t,t2-t1,t2-t)))
for k,v in ts.items():print(k,list(map(stats.median,zip(*v))),v)
for x in ('1e308','1e-160',"'inf'::double", "0.0"):
 con.execute('create or replace table d as select '+x+'::double x,1.0::double z, 1.0::double y')
 print(x,con.execute(bg).fetchone()[-1])
