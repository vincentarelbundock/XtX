"""Reproduce the cross-case comparisons in README.md."""
import csv
from pathlib import Path
from statistics import median

rows=list(csv.DictReader((Path(__file__).parent/'results.csv').open()))
def key(r):
    return tuple(r[c] for c in ('kernel','n','a','b','groups','layout','requested','weights'))
data={p:{key(r):r for r in rows if r['policy']==p} for p in ('128','16','off','block','sqrt','bygroup')}
ref=data['128']
assert len(rows)==1140 and len(ref)==190
print('policy median_ratio max_ratio median_ms_sum use_count peak_extra_mib max_decimal max_positive max_signed max_cancel lost_cancel max_late')
for p,d in data.items():
    assert d.keys()==ref.keys()
    assert all(r['workers']==r['requested'] for r in d.values())
    pos=[k for k in d if k[-1]=='positive']
    timed=[k for k in pos if k[:2]!=('factor','1048576')]
    ratios={k:float(d[k]['median_ms'])/float(ref[k]['median_ms']) for k in timed}
    print(p,round(median(ratios.values()),3),round(max(ratios.values()),3),
          round(sum(float(d[k]['median_ms']) for k in timed),2),
          sum(int(d[k]['tables'])>0 for k in pos),round(max(int(d[k]['merge_bytes']) for k in pos)/2**20,3),
          *[max(float(r['max_scaled_eps']) for k,r in d.items() if k[-1]==w) for w in ('decimal','positive','signed')],
          max(float(r['weight_error']) for k,r in d.items() if k[-1]=='cancel'),
          sum(int(r['weight_lost']) for k,r in d.items() if k[-1]=='cancel'),
          max(float(r['weight_error']) for k,r in d.items() if k[-1]=='late'))
    print('Worst time ratio',max(ratios,key=ratios.get))
