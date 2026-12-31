import csv,sys,collections

for path in sys.argv[1:]:
    cases=collections.defaultdict(list)
    with open(path) as f:
        for d in csv.DictReader(f):
            times=tuple(float(d[x+'_ms']) for x in ['current','direct','runs'])
            if int(d['n'])<500000: continue
            for k in ['all',d['layout'],d['layout']+'_'+d['levels'],'threads_'+d['workers'],'op_'+d['op']]:
                cases[k].append(times)
    print(path,'cases, current ms, direct ms, runs ms, worst direct increase ms, worst run increase ms')
    for k,ls in sorted(cases.items()):
        print(k,len(ls),*[round(sum(col),3) for col in zip(*ls)],
              *[round(max(row[j]-row[0] for row in ls),3) for j in [1,2]])
