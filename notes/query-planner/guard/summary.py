"""Combine the isolated R parallel sweep with the other runs. Run here."""
import csv, statistics, pathlib
families={
    'outside': 'outside outside_diag',
    'unsupported': 'unsupported groups factor factor_groups',
    'partial': 'matrix_rhs partial designs coefficients keep',
    'established': 'gram_pair weighted_pair quadratic factor_pair row_program full_and_diag',
    'long graphs': 'complex many_rhs many_partial',
    'fallback': 'nan_tail extreme_tail',
    'eligible': 'numeric integer panel diag',
}
family={name:key for key,names in families.items() for name in names.split()}
def load(name):
    with open(name+'.csv') as f:
        return list(csv.DictReader(f))
rows=[r for r in load('sweep') if r['host']!='r' or r['threads']!='4']
if pathlib.Path('isolated.csv').exists():
    rows.extend(load('isolated'))
for r in rows:
    r['family']=family[r['case']]
with open('results.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
def delta(r, key):
    return float(r['new_'+key])-float(r['base_'+key])
def med(rs,key):
    return statistics.median(delta(r,key) for r in rs)
def ratio(rs):
    return statistics.median(float(r['ratio']) for r in rs)
def line(rs):
    return '%.3f | %+.3f | %+.1f | %+.1f | %+.2f' % (ratio(rs),med(rs,'ms'),med(rs,'plan_us'),med(rs,'record_us'),med(rs,'rise_mb'))
for host in ['r','py']:
    large=[r for r in rows if r['host']==host and int(r['n'])>503]
    small=[r for r in rows if r['host']==host and int(r['n'])==503 and r['family'] not in ['long graphs','eligible']]
    controls=[r for r in large if r['family']!='eligible']
    print(host,len(large),'large controls',len(controls),line(controls),'small',line(small))
    for key in families:
        rs=[r for r in large if r['family']==key]
        print('|',host,'|',key,'|',len(rs),'|',line(rs),'|')
    for name,rs in [('small',small),('large',controls),('eligible',[r for r in large if r['family']=='eligible'])]:
        print(name,'max',*[round(max(delta(r,k) for r in rs),3) for k in ['ms','plan_us','record_us','rise_mb']])
    for r in sorted(controls,key=lambda r:-float(r['min_ratio']))[:8]:
        print(r['case'],r['p'],r['threads'],r['ratio'],r['min_ratio'],r['max_ratio'],r['delta_ms'])
