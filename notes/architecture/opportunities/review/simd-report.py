from csv import DictReader
from collections import defaultdict
from statistics import median
rows = defaultdict(list)
with open('review/simd-raw.tsv') as f:
    for r in DictReader(f,delimiter='\t'):
        rows[r["case"],r["n"],r["p"],r["g"]].append(r)
print("case\tn\tp\tg\tafter_us\tnoSIMD_us\tratio\tfirst\tsecond\tidentical")
for k,data in rows.items():
    assert [r['variant'] for r in data]==['after','noSIMD','noSIMD','after']
    a,b,c,d=[float(r["median_us"]) for r in data]
    x,y=median((a,d)),median((b,c))
    same=len({r["sha256"] for r in data})==1
    print(*k, round(x,2),round(y,2),round(x/y,3),round(a/b,3),round(d/c,3),same,sep='\t')
    assert same
