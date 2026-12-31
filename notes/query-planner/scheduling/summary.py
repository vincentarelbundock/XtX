import csv
for host in ('r','python'):
    rows=list(csv.DictReader(open(host+'.csv')))
    data={(r['op'],r['n'],r['mode']):r for r in rows if r['workers']=='4'}
    for m in ('1','2','3'):
        changed=[]
        for (op,n,mode),base in data.items():
            if mode!='0' or (op,n,m) not in data:continue
            z=data[op,n,m]
            if z['chosen']==base['chosen']:continue
            changed.append((float(z['wall_us'])-float(base['wall_us']),op,n,base['chosen'],z['chosen'],float(base['wall_us']),float(z['wall_us']),float(z['cpu_us'])-float(base['cpu_us'])))
        print(host,m,len(changed),"wall",round(sum(a[0] for a in changed),1),"CPU",round(sum(a[-1] for a in changed),1),"wins",sum(a[0]<0 for a in changed))
        if changed:print('  best',min(changed),'worst',max(changed))
    for mode in '0123':
        subset=[r for r in rows if r['mode']==mode and r['workers']=='4' and int(r['n'])<1048576]
        print(host,mode,'peak RSS',max(float(r['peak_MiB']) for r in subset),'max delta',max(float(r['delta_MiB']) for r in subset),'largest height changed',max((int(r['n']) for r in subset if r['chosen']!=data[r['op'],r['n'],'0']['chosen']),default=0))
from statistics import median
interrupt=list(csv.DictReader(open('interrupts.csv')))
for m in ('0','4','8','14'):
    a=[float(r['delay_ms']) for r in interrupt if r['mode']==m]
    print('signal',m,median(a),max(a))
