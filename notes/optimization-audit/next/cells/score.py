import collections
import csv
from pathlib import Path
import sys

here=Path(sys.argv[1]) if len(sys.argv)>1 else Path('.')
data=collections.defaultdict(dict)
for row in csv.DictReader((here/'results.csv').open()):
    data[int(row['id'])][row['policy']]=row

def cost(x,b,t,r):
    return float(x['plan_ms'])+b*(float(x['build_ms'])+t*float(x[f'apply{r}_ms']))

print('designs', len(data), 'max_error',max(float(x['max_relerr']) for d in data.values() for x in d.values() if x['route']!='Rows'))
cases=[d for d in data.values() if d['one']['route']!='Rows']
for pol in ('none','maps','sums'):
    changed=[d for d in cases if d['one']['route']!=d[pol]['route']]
    print(pol,len(changed),'changes', len(cases),'compact')
    for b,t,r in [(1,1,1),(1,10,1),(1,100,1),(10,1,1),(10,10,1),(1,10,4)]:
        base=[cost(d['one'],b,t,r) for d in changed]
        test=[cost(d[pol],b,t,r) for d in changed]
        diff=[(y-x,int(d['one']['id'])) for x,y,d in zip(base,test,changed)]
        print(f'{b}x{t}x{r} {sum(base):.1f} -> {sum(test):.1f} ms, wins {sum(y<0 for y,i in diff)} worst {max(diff)} best {min(diff)}')

for file in ('loops.csv','repeat.csv'):
    if not (here/file).exists(): continue
    print(file)
    grid=collections.defaultdict(dict)
    for r in csv.DictReader((here/file).open()):
        grid[int(r['id']),r['task']][r['policy']]=r
    for task in ('CG','reweight','repeat'):
        print(task)
        pairs=[]
        for (i,k),rows in grid.items():
            if k!=task: continue
            x,y=rows['one'],rows['none']
            print(i,x['route'],y['route'],x['iters'],y['iters'],x['ms'],y['ms'])
            pairs.append((float(x['ms']),float(y['ms'])))
        print('sums',sum(x for x,y in pairs),sum(y for x,y in pairs),'wins',sum(y<x for x,y in pairs))
