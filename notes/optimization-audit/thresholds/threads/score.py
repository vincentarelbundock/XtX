"""Run inside this directory after collecting all four profiles."""
import csv, collections, statistics as st
from pathlib import Path

def read(name):
    return list(csv.DictReader(Path(name + '.csv').open()))

with open('cases.csv','w') as out:
    writer=csv.writer(out,lineterminator='\n')
    writer.writerow(['run','operation','n','p','request','floor','last_choice','median_us','min_us','max_us'])
    for run in ['floor','four','eight','full']:
        groups=collections.defaultdict(list)
        for row in read(run):
            key=(row['operation'],int(row['n']),int(row['p']),int(row['request']),int(row['floor']),int(row['last_choice']))
            groups[key].append(float(row['us']))
        assert len(groups)=={'floor':300,'four':117,'eight':156,'full':195}[run]
        for key, times in sorted(groups.items()):
            assert len(times)==5
            writer.writerow([run,*key,st.median(times),min(times),max(times)])
rows=read('cases')
for run in ['floor','four','eight','full']:
    data=collections.defaultdict(dict)
    for r in rows:
        if r['run']!=run: continue
        label=int(r['request'])
        if run=='floor': label=int(r['floor']) if label>1 else 0
        data[r['operation'],int(r['n']),int(r['p'])][label]=(float(r['median_us']),int(r['last_choice']))
    labels=sorted(next(iter(data.values())))
    ref=8192 if run=='floor' else labels[-2]
    print(run,'reference',ref,'cases',len(data),'per-policy total ms, savings vs ref ms, max loss ms, changed last count')
    for j in labels:
        total=sum(row[j][0] for row in data.values())
        delta=[row[j][0]-row[ref][0] for row in data.values()]
        print(j,*(round(x/1000,3) for x in [total,-sum(delta),max(delta)]),sum(row[j][1]!=row[ref][1] for row in data.values()))
    if run=='floor':
        for j in labels[1:]:
            diff=[row[j][0]-row[ref][0] for row in data.values() if row[j][1]!=row[ref][1]]
            if diff: print(j,'changed only, excess us',round(sum(diff),2),'range',min(diff),max(diff))
    for op in sorted({k[0] for k in data}):
        print(op,*[round(sum(row[j][0] for k,row in data.items() if k[0]==op)/1000,3) for j in labels])
fixed=read('fixed')
assert len(fixed)==180
for cores in ['8','16']:
    for seed in ['811','812']:
        for policy in ['one','default','all']:
            by_op=collections.defaultdict(list)
            for row in fixed:
                if (row['available'],row['seed'],row['policy'])==(cores,seed,policy):
                    by_op[row['operation']].append(row)
            assert len(by_op)==5 and all(len(s)==3 for s in by_op.values())
            def sums(field):
                return sum(st.median(float(t[field]) for t in s) for s in by_op.values())
            print(cores,seed,policy,'total wall/CPU',round(sums('ms'),2),round(sums('cpu_ms'),2),
                  *[round(st.median(float(t['ms']) for t in s),2) for s in by_op.values()])
serial=read('serial')
assert len(serial)==60
for cpus in ['0-7','0-15']:
    for seed in ['811','812']:
        by_op=collections.defaultdict(list)
        for row in serial:
            if row['cpus']==cpus and row['seed']==seed:
                by_op[row['operation']].append(row)
        print(cpus,seed,'OMP=1',*[round(sum(st.median(float(t[field]) for t in s) for s in by_op.values()),2) for field in ['ms','cpu_ms']])
