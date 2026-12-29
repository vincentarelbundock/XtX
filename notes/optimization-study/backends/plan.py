"""Compare equivalent within Grams over complete, finite, non-null data. One worker per engine."""
from time import perf_counter
from statistics import median
from pathlib import Path
import sqlite3, duckdb, subprocess, os, math
queries = {
'join':"""SELECT SUM(dx*dx), SUM(dx*dy), SUM(dy*dy) FROM (
  SELECT d.x-m.mx AS dx, d.y-m.my AS dy FROM d LEFT JOIN
    (SELECT g, SUM(x)/COUNT(*) AS mx, SUM(y)/COUNT(*) AS my FROM d GROUP BY g) AS m
  ON d.g=m.g) AS w""",
'window':"""SELECT SUM(dx*dx), SUM(dx*dy), SUM(dy*dy) FROM (
  SELECT x-SUM(x) OVER grp / COUNT(*) OVER grp AS dx,
         y-SUM(y) OVER grp / COUNT(*) OVER grp AS dy
  FROM d WINDOW grp AS (PARTITION BY g)) AS w"""
}
N=100000
def trials(engine,c,query):
    for G in [int(g) for g in os.environ.get("GROUPS_TEST", "100,5000").split(",")]:
        c('DROP TABLE IF EXISTS d')
        if engine=='sqlite':
            src=f"WITH RECURSIVE ids(i) AS (VALUES(0) UNION ALL SELECT i+1 FROM ids WHERE i<{N-1})"
            tab="ids"
        else:
            src=""; tab=f"generate_series(0,{N-1}) AS t(i)"
        c(f'CREATE TABLE d AS {src} SELECT i%{G} AS g, ((i*13)%2243)/1024e0 AS x, ((i*73)%8089)/2048e0 AS y FROM {tab}')
        if engine=='postgres':
            c('ALTER TABLE d ALTER COLUMN x TYPE double precision, ALTER COLUMN y TYPE double precision')
        for index in ([False,True] if engine=='sqlite' else [False]):
            if index: c('CREATE INDEX cover ON d(g,x,y)')
            c('ANALYZE d')
            times={k:[] for k in queries}
            for i in range(6):
                for k in (list(queries) if i%2==0 else list(queries)[::-1]):
                    t=perf_counter()
                    v=query(queries[k])
                    t=1000*(perf_counter()-t)
                    if i: times[k].append(round(t,3))
                    if i==0 and k=='join': ref=v
                    assert all(math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-9) for a,b in zip(ref,v)), (v,ref)
            label=f"{engine}-{G}-{'cover' if index else 'heap'}"
            print(label, "medians_ms", *(median(ts) for ts in times.values()),"gram",ref,"samples",times)
            for k,q in queries.items():
                plan=c(('EXPLAIN QUERY PLAN ' if engine=='sqlite' else 'EXPLAIN ')+q)
                Path(f'{label}-{k}.txt').write_text('\n'.join(str(row[-1]) for row in plan))
d=duckdb.connect(config={'threads':1})
print('duckdb',duckdb.__version__,'sqlite',sqlite3.sqlite_version)
trials('duckdb',lambda s:d.execute(s).fetchall(),lambda s:d.execute(s).fetchone())
d.close()
s=sqlite3.connect(':memory:')
s.execute('PRAGMA temp_store=MEMORY')
trials('sqlite',lambda q:s.execute(q).fetchall(),lambda q:s.execute(q).fetchone())
s.close()
if os.environ.get('XTX_BENCH_SOCKET') == str(Path.cwd() / 'pg'):
    p=subprocess.Popen(['psql','-h',os.environ['XTX_BENCH_SOCKET'],'-qXAt','-v','ON_ERROR_STOP=1','-d','postgres'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    def command(sql):
        p.stdin.write(sql+";\n\\echo done\n");p.stdin.flush()
        result=[]
        for line in p.stdout:
            if line.strip()=='done':return result
            result.append(line.rstrip().split('|'))
        raise RuntimeError(sql)
    print(command("SHOW server_version"))
    command('CREATE SCHEMA benchmark_' + str(os.getpid()))
    command('SET search_path TO benchmark_' + str(os.getpid()))
    command("SET max_parallel_workers_per_gather=0")
    command("SET work_mem='64MB'")
    trials('postgres',command,lambda sql:tuple(map(float,command(sql)[0])))
    command('DROP SCHEMA benchmark_' + str(os.getpid()) + ' CASCADE')
    p.stdin.close();p.wait()
