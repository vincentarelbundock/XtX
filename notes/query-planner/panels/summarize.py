import csv
from pathlib import Path
from statistics import median
from collections import defaultdict
import sys
root = Path(sys.argv[1])
for file in sorted(root.glob('*-[14].csv')):
    rows = list(csv.DictReader(file.open()))
    rec = defaultdict(list)
    for line in file.with_suffix('.log').read_text().splitlines():
        a = line.split(',')
        if a[0]=='case':
            key=tuple(a[1:])
        elif a[0] in ('tiles','panel','tile'):
            rec[key].append(a)
    for op in dict.fromkeys(x['operation'] for x in rows):
        def stats(i):
            s=[x for x in rows if x['operation']==op and int(x['trial'])==i]
            events=[v for x in s for v in rec[tuple(list(x.values())[:6])]]
            tiles=[v for v in events if v[0]=='tile']
            buffers=[v for v in events if v[0]!='tile']
            ms=[float(x['ms']) for x in s]
            return ms, [round(sum(ms),2),round(sum(float(x['cpu_ms']) for x in s),2),
                    round(max(float(x['rise_MiB']) for x in s),2),
                    max(float(x['max_error']) for x in s),
                    sum(int(t[4]) for t in tiles),max([float(t[5]) for t in tiles] or [0]),
                    max([int(t[3]) for t in buffers] or [0]),sorted(set(int(t[1]) for t in events))]
        a,r=stats(0)
        b,s=stats(1)
        print(file.stem,op,round(median(y/x for x,y in zip(a,b)),3),r,s)
