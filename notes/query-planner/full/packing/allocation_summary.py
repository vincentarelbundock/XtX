"""Report paired median elapsed time and peak live arena storage."""
import csv
import sys
from statistics import median

with open(sys.argv[1]) as f:
    cases = list(csv.DictReader(f))
assert len(cases) == 56
for x in cases:
    x['base_mib'] = int(x['base_bytes']) / 2**20
    x['test_mib'] = int(x['candidate_bytes']) / 2**20
    x['delta_ms'] = float(x['candidate_ms']) - float(x['base_ms'])
    x['ratio'] = float(x['candidate_ms']) / float(x['base_ms'])
print('Identical output bytes', sum(int(x['same_bits']) for x in cases))
print('Memory reduced', sum(x['test_mib'] < x['base_mib'] for x in cases))
print('Memory increased', sum(x['test_mib'] > x['base_mib'] for x in cases))
for kind in ['matrix','columns','mixed','factor','all']:
    for t in ('1','4'):
        g = [x for x in cases if (kind == 'all' or x['kind'] == kind) and x['threads'] == t]
        print(kind, t, len(g), round(median(x['ratio'] for x in g),3),
              round(max(x['delta_ms'] for x in g),3))
for x in sorted(cases, key=lambda x:x['delta_ms'], reverse=True)[:6]:
    print(x['kind'],x['n'],x['threads'],x['weighted'],x['base_ms'],x['candidate_ms'])
print("Weighted cases")
for x in cases:
    if x['weighted']=='1' and x['kind']!='factor':
        print(x['kind'],x['n'],x['threads'],round(x['base_mib'],3),round(x['test_mib'],3),
              round(float(x['base_ms']),3),round(float(x['candidate_ms']),3))
