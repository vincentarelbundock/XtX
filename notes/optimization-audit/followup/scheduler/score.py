import csv,statistics,sys,collections
median=statistics.median
policies=['base','no_floor','products','no_fixed','both','all']
data=collections.defaultdict(list)
for path in sys.argv[1:]:
    for r in csv.DictReader(open(path)):
        data[r['op'],r['n'],r['request']].append(r)
results=[]
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow(['op','n','request','policy','workers','median_us','change_us','max_error'])
for (op,n,t),rows in data.items():
    times={k:median(float(x['us']) for x in rows if x['workers']==k) for k in set(x['workers'] for x in rows)}
    for key in policies+['serial']:
        k=rows[0][key] if key!='serial' else '1'
        base=rows[0]['base']
        assert all(r['base']==base and (key=='serial' or r[key]==k) for r in rows)
        delta=times[k]-times[base]
        out.writerow([op,n,t,key,k,round(times[k],3),round(delta,3),max(float(x['max_error']) for x in rows if x['workers']==k)])
        if k!=base: results.append((key,t,op.startswith('held'),delta,op,n,k,base))
for t in sorted(set(i[1] for i in results)):
    for held in (False,True):
        for key in policies[1:]:
            a=[x[3:] for x in results if x[:3]==(key,t,held)]
            if a: print(t,held,key,len(a),sum(x[0]<0 for x in a),round(sum(x[0] for x in a),1),min(a),max(a),file=sys.stderr)
