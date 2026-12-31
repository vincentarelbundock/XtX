import csv,statistics
from statistics import median
for host in ['r','python']:
    rows=list(csv.DictReader(open('selected-'+host+'.csv')))
    log=list(csv.DictReader(open('selected-'+host+'-trace.csv')))
    assert len(rows)==len(log)
    for x,y in zip(rows,log):
        assert x['mode']==y['mode'] and x['k']==y['na'] and x['n']==y['n']
    print(host,'largest difference',max(float(x['max_diff']) for x in rows))
    for policy in [1,2]:
        sel=[i for i in range(0,len(rows),3) if log[i]['block']!=log[i+policy]['block']]
        ratios=[float(rows[i+policy]['wall_ms'])/float(rows[i]['wall_ms']) for i in sel]
        print(policy,'cases',len(sel),'faster',sum(z<1 for z in ratios),'median ratio',median(ratios))
        print('peak sampled RSS increases',[(max(float(rows[i+j]['delta_MiB']) for i in sel)) for j in [0,policy]])
    for i in range(0,len(rows),3):
        x=rows[i]
        if int(x['k']) in [65535,65536] and int(x['sources'])>8 and x['weighted']=='0':
            print(x['n'],x['k'],log[i]['chosen'],*[rows[i+j]['wall_ms'] for j in range(3)])
for width in [1,2,8,32]:
    for orientation in ['na','nb']:
        a=[r for r in csv.DictReader(open('selected-directions.csv')) if int(r[orientation])==width]
        z=[float(r['ordered_ms'])/float(r['uncapped_ms']) for r in a]
        if z:print(width,orientation,len(z),sum(v<1 for v in z),round(median(z),3))
