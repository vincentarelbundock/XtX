"""Summarise paired warm runs for the joint planner audit."""
import csv
from pathlib import Path
import statistics
import subprocess
import sys

here = Path(__file__).parent
folder = Path(sys.argv[1])
dest = here / 'audit-python.csv'
families = {
    'outside': 'outside outside_diag',
    'unsupported': 'unsupported groups factor factor_groups',
    'partial': 'matrix_rhs partial designs coefficients keep',
    'established': 'gram_pair weighted_pair quadratic factor_pair row_program full_and_diag',
    'long graphs': 'complex many_rhs many_partial',
    'fallback': 'nan_tail extreme_tail derived_nan derived_extreme',
    'reductions': 'numeric integer boolean panel diag',
    'selection': 'selected mixed_selected trace',
}
category = {k: g for g,v in families.items() for k in v.split()}
res = subprocess.run([sys.executable, str(here / 'guard/compare.py'), str(folder), 'py', str(dest)],
                     text=True, capture_output=True, check=True)
if 'CHECK' in res.stdout:
    print(res.stdout)
    raise ValueError('Output checks differ')
with dest.open() as f:
    rows = list(csv.DictReader(f))
assert all(int(r['rounds']) == 2 for r in rows)
for r in rows:
    r['family'] = category[r['case']]
with dest.open('w') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
def delta(r, k):
    return float(r['new_'+k])-float(r['base_'+k])
def summarize(rs):
    if not rs:
        return
    med = statistics.median
    print(len(rs), round(100*(med(float(r['ratio']) for r in rs)-1),1),
          *[round(med(delta(r,k) for r in rs),3) for k in ('ms','plan_us','record_us','rise_mb')],
          round(max(delta(r,'rise_mb') for r in rs),2))
for small in (False,True):
    print('small',small)
    data = [r for r in rows if (int(r['n']) == 503)==small]
    for g in families:
        print(g,end=' ')
        summarize([r for r in data if r['family']==g])
    for t in ['1','4']:
        print(t,end=' ')
        summarize([r for r in data if r['threads']==t])
for r in sorted(rows,key=lambda r:-delta(r,'ms'))[:12]:
    print(*(r[k] for k in ('threads','case','n','base_ms','new_ms','min_ratio','max_ratio','new_steps')))
