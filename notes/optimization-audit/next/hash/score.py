import sys
import csv
from collections import defaultdict
from pathlib import Path
here=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
for csvfile in ['trials.csv','holdout.csv']:
    cases=defaultdict(dict)
    for r in csv.DictReader((here/csvfile).open()):
        key=tuple(r[k] for k in ['kernel','n','distinct','span','columns','shuffled','limit'])
        cases[key][r['policy']]=float(r['median_ms'])
    print(csvfile)
    rows=[v for k,v in cases.items() if k[0]=='rows']
    for p in rows[0]:
        costs=[v[p]-v['current'] for v in rows]
        print(p,len(rows),round(sum(v[p] for v in rows),2),sum(x>1 for x in costs), round(max(costs),2))
    keys=[(int(k[1]),int(k[3]),v) for k,v in cases.items() if k[0]!='rows']
    if keys:
        print(len(keys),'single-column comparisons')
        for multiplier in [0,1,4,8,16]:
            print(multiplier,round(sum(v['table' if span<=multiplier*n else 'hash'] for n,span,v in keys),2))
