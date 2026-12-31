import csv
from pathlib import Path
from statistics import median
import sys
samples, b = {}, {}
for name in ('before','after'):
    for f in Path(sys.argv[1]).glob(name+'-*.txt'):
        for line in f.read_text().splitlines():
            g,k,m,r,t,n=line.split()
            tag = int(g),int(k),int(m)
            if r!='0': samples.setdefault(tag,{}).setdefault(name,[]).append(float(t)*1000)
            b[tag,name]=int(n)
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow(['levels','keys','nonzero_miss','old_ms','new_ms','new_over_old','scratch_saved_bytes'])
for tag in sorted(samples):
    old,new=map(median,samples[tag].values())
    out.writerow([*tag,round(old,3),round(new,3),round(new/old,3),b[tag,'before']-b[tag,'after']])
