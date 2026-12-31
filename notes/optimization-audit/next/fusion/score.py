import csv,sys
rows=list(csv.DictReader(open(sys.argv[1])))
assert len(rows)==156
print("maximum scaled error",max(float(r['relative_error']) for r in rows))
for r in rows:
    r['base_ms']=r['on_ms'] if int(r['base_fused']) else r['off_ms']
    assert int(r['base_fused'])==(int(r['p'])**2<=int(r['n']) and int(r['r'])<=int(r['p']))
    r['group']='p2' if int(r['p'])**2>int(r['n']) else 'wide' if int(r['r'])>int(r['p']) else 'allowed'
for k in ['all','numeric','indicator','mixed','p2','wide','allowed','1','2']:
    subset=[r for r in rows if k in ('all',r['kind'],r['group'],r['workers'])]
    print(k,len(subset),'base,off,on,direct,trim')
    for v in ['base','off','on','direct','trim']:
        a=[float(r[v+'_ms']) for r in subset]
        delta=[x-float(r['base_ms']) for x,r in zip(a,subset)]
        i=delta.index(max(delta))
        print(v, round(sum(a),1),sum(x<0 for x in delta),round(max(delta),2),list(subset[i].values())[:6])
