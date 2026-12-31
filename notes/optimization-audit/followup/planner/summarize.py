import csv
from collections import Counter,defaultdict
from pathlib import Path

root=Path(__file__).resolve().parent
data=defaultdict(dict)
for r in csv.DictReader((root/'cells.csv').open()):
    key=(r['design'],int(r['n']),int(r['m']),int(r['threads']),int(r['rhs']))
    data[key][r['policy']]=r

def total(r,count):
    return float(r['plan_ms'])+float(r['build_ms'])+count*float(r['mult_ms'])

print('design n m T rhs | selected | 1 and 100 applications including setup (ms) | (plan + numbers) MiB')
for key, row in data.items():
    policy=row['auto']['route']
    if key[1:2]!=(120000,) or key[3:]!=(1,1): continue
    print(*key,policy,' '.join(f"{k} {total(v,1):.2f}/{total(v,100):.1f} {int(v['retained_bytes'])/2**20:.2f}" for k,v in row.items()))
print('max relative error',max(float(r['relerr']) for row in data.values() for r in row.values()))
for n in (12000,120000):
    for count in (1,10,100):
        q=[row for k,row in data.items() if k[1]==n]
        wins=Counter(min((k for k in row if k!='auto'),key=lambda k:total(row[k],count)) for row in q)
        print(n,count,wins,'selected',Counter(row['auto']['route'] for row in q))
        for route in ('auto','Cells','Rows','Pairs'):
            cost=sum(total(row.get(route,row['auto']),count) for row in q)
            print(route,round(cost,1),end=' ')
        print()
