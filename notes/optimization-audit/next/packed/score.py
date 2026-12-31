"""Pair matching measurements, averaging each build's two medians."""
import csv
from pathlib import Path
import sys
root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
def read(name):
    with (root/(name+'.csv')).open() as f:
        return list(csv.reader(f))[1:]
rows = []
for group in zip(*(read(v) for v in ['oldA','newA','newB','oldB']), strict=True):
    a,b,c,d = group
    assert all(row[:8]==a[:8] for row in group)
    old,new = [(float(i[8])+float(j[8]))/2 for i,j in ((a,d),(b,c))]
    rows.append((old,new,int(a[7]),int(a[1]),a[5],max(float(r[9]) for r in group)))
assert len(rows)==80
print('Maximum scaled error',max(row[-1] for row in rows))
for t in [1,4,None]:
    for large in [False,True]:
        r=[row for row in rows if (not t or row[2]==t) and (not large or row[3]>2048)]
        print(t,large,len(r),sum(x[0]>x[1] for x in r),*[round(sum(x[j] for x in r),2) for j in (0,1)],
              max((x[1]-x[0],x) for x in r))
for row in rows:
    if row[1]>row[0]+1: print('loss over 1ms',row)
