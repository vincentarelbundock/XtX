import csv,statistics,sys,collections,pathlib,math
root,tag,out=sys.argv[1:]
rows=collections.defaultdict(lambda:collections.defaultdict(dict))
for path in sorted(pathlib.Path(root).glob(tag+'-*.csv')):
    run=path.stem.split('-')[-2]
    for r in csv.DictReader(path.open()):
        rows[r['host'],int(r['threads']),int(r['n']),int(r['p']),r['case']][run][r['build']]=r
cols='ms plan_us record_us peak_mb rise_mb passes'.split()
def same(a,b):
    return len(a)==len(b) and all(math.isclose(float(x),float(y),abs_tol=1e-6,rel_tol=1e-6)
                        for v,w in zip(a,b) for x,y in zip(v.split('/'),w.split('/')))
results=[]
for key,tests in rows.items():
    a=[];b=[]
    for pair in tests.values():
        if len(pair)!=2:continue
        x=pair['base'];y=next(v for k,v in pair.items() if k!='base')
        if not same(x['check'].split(':'),y['check'].split(':')):print("CHECK",key)
        a.append(x);b.append(y)
    if not a:continue
    r=dict(zip('host threads n p case'.split(),key));r['rounds']=len(a)
    for c in cols:
        for which,items in [('base',a),('new',b)]:
            r[which+'_'+c]=round(statistics.median(float(v[c]) for v in items),5)
    r['delta_ms']=round(r['new_ms']-r['base_ms'],5)
    ratios=[float(y['ms'])/float(x['ms']) for x,y in zip(a,b)]
    r['ratio']=round(r['new_ms']/r['base_ms'],4)
    r['min_ratio']=round(min(ratios),4); r['max_ratio']=round(max(ratios),4)
    r['base_steps']=a[0]['steps'];r['new_steps']=b[0]['steps']
    results.append(r)
with open(out,'w') as f:
    writer=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(results)
for lang in ['py','r']:
    ls=[x for x in results if x['host']==lang]
    if not ls:continue
    print(lang,len(ls))
    for col in ['delta_ms','ratio','plan_us','rise_mb']:
        def change(x):return x[col] if col in x else x['new_'+col]-x['base_'+col]
        print(col,' '.join('%s-%s-%s %.3f'%(r['case'],r['p'],r['threads'],change(r)) for r in sorted(ls,key=change,reverse=True)[:6]))
