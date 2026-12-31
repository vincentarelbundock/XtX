from pathlib import Path
import csv,sys
src=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('results.csv')
cases={}
for r in csv.DictReader(src.open()):
    key=tuple(int(r[k]) for k in ('n','k','G','row_major','request','layout'))
    cases.setdefault(key,{})[r['policy']]=r
for kind in list(next(iter(cases.values())))[1:]:
    for selector in ('all','changed','narrow','other'):
        rows=[]
        for key,d in cases.items():
            n,k,G,rm,nt,layout=key
            b=d['base']; v=d[kind]
            changed=(v['row_parts'],v['col_parts'])!=(b['row_parts'],b['col_parts'])
            if selector=='changed' and not changed:continue
            if selector=='narrow' and not (1<k<nt):continue
            if selector=='other' and (1<k<nt):continue
            rows.append((float(b['ms']),float(v['ms']),int(v['bytes'])-int(b['bytes']),key))
        if not rows: continue
        print(kind,selector,len(rows),'wins',sum(b<a for a,b,c,k in rows),'ms',round(sum(a for a,b,c,k in rows),3),'->',round(sum(b for a,b,c,k in rows),3),'max extra bytes',max(c for a,b,c,k in rows),'worst',max((round(b-a,3),k) for a,b,c,k in rows))
for key,d in cases.items():
    n,k,G,rm,nt,layout=key
    if nt==4 and k in (2,3) and n>50000:
        print(key,*[f"{v} {float(r['ms']):.3f}" for v,r in d.items()])
