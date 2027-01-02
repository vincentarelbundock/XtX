import statistics as st
import sys
import collections
from pathlib import Path
rows=collections.defaultdict(dict)
for line in Path(__file__).with_name('python.tsv').read_text().splitlines():
    v,r,k,start,peak,delta,norm,*samples=line.split()
    rows[k].setdefault(v,[]).extend(map(float,samples))
versions=['main','before','after','noCross','noTiles','noSIMD','fmaOnly','final']
print('ms',*versions,sep='\t')
for name,metrics in rows.items():
    print(name,*[round(st.median(metrics[v]),3) if v in metrics else '-' for v in versions],sep='\t')

def table(label, data):
    print(label,'main','before','final',sep='\t')
    for name, metrics in data.items():
        print(name,*[round(st.median(metrics[v]),3) if v in metrics else '-' for v in ('main','before','final')],sep='\t')

def series():
    return collections.defaultdict(lambda: collections.defaultdict(list))

paired, memory, r = series(),series(),series()
for line in Path(__file__).with_name('paired.tsv').read_text().splitlines():
    v,run,k,start,peak,delta,norm,*samples=line.split()
    paired[k][v].extend(map(float,samples))
    memory[k][v].append(int(delta))
for line in Path(__file__).with_name('r.tsv').read_text().splitlines():
    v,k,mode,n,p,rep,ms,err,checksum=line.split()
    r[mode+'_'+k][v].append(float(ms))
table('Python_ms',paired)
table('Python_HWM_growth_KiB',memory)
table('R_ms',r)
