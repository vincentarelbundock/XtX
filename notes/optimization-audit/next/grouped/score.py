"""Score measured routes for the exact synthetic formulas in bench.R."""
import csv
from pathlib import Path
import sys
d = Path(sys.argv[1])
def aggregate(r):
    # Grid size = sum of term-pair moment lengths. Factors on left/right
    # have separate arrays. Each numeric component has width 1.
    a,b = int(r['p']),int(r['q'])
    kind = r['kind']
    terms = dict(factor=2,slope=4,integer=3,logical=3,mixed=18,wide=50)[kind]
    extra = dict(factor=1,slope=2,integer=1,logical=2,mixed=1,wide=1)[kind]
    return (a+extra)*(b+extra) <= int(r['n'])*terms**2

out = csv.writer(sys.stdout,lineterminator='\n')
out.writerow(['mode','sample','workers','cases','chosen_ms','always_rows_ms','always_struct_ms','aggregate_ms','best_ms','max_rows_loss_ms','max_struct_loss_ms','max_aggregate_loss_ms'])
for k in ('groups','rect'):
    for t in (1,2):
        for label in ('main','tails'):
            f = d/((k if label=='main' else 'tails')+str(t)+'.csv')
            if not f.exists(): continue
            rows = [r for r in csv.DictReader(f.open()) if (int(r['groups'])>0)==(k=='groups')]
            if not rows:continue
            measures=[]
            for r in rows:
                a,b=float(r['rows_ms']),float(r['struct_ms'])
                chosen=b if r['stock']=='struct' else a
                c=b if k=='rect' and aggregate(r) else a
                measures.append([chosen,a,b,c,min(a,b),a-chosen,b-chosen,c-chosen])
            vals=[round((sum if i<5 else max)(v),3) for i,v in enumerate(zip(*measures))]
            if k=='groups': vals[3]=vals[7]=''
            out.writerow([k,label,t,len(rows),*vals])
