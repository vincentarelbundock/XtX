"""Replay alternatives from paired C route medians, no dispatch overhead."""
import csv
import sys

def score(path):
    with open(path) as src:
        data = list(csv.DictReader(src))
    print(path, len(data), 'cases', 'largest absolute difference', max(float(d['error']) for d in data))
    print('map policy,route policy,ms,slower than stock by >1ms,worst regression ms,worst case')
    for mode in ['none', 'fresh', 'reuse']:
        totals = {}
        for d in data:
            n, p, support, stock, bounded = (int(d[k]) for k in ['n','p','support','stock_rows','bounded'])
            assert support**2 <= p
            factor = d['type'] in ('factor','cross','add')
            # For reuse assume the map is already available for every all-factor design.
            group = bounded and mode=='fresh' or factor and mode=='reuse'
            route = 'plain' if not group else ('cold' if mode=='fresh' else 'reuse')
            rows, table = float(d[route+'_ms']), float(d['table_ms'])
            base = rows if stock else table
            for label, use_rows in {
                'stock': stock,
                'drop floor': True,
                'tables': False,
                'factor only': factor,
                'group only': group,
                'group or V exceeds result': group or p*p > n,
                'group or V exceeds active pairs': group or p*p > n*support**2,
                'faster observed': rows < table,
            }.items():
                t = rows if use_rows else table
                rec = totals.setdefault(label,[0, 0, 0, '-'])
                rec[0] += t
                rec[1] += t-base > 1.
                if t-base > rec[2]:
                    rec[2:] = [t-base, f"{d['type']} n={n} p={p} T={d['workers']}"]
        for label,(ms,hits,delta,case) in totals.items():
            print(f'{mode},{label},{ms:.2f},{hits},{delta:.2f},{case}')
    for kind in ['cold_ms','reuse_ms','plain_ms']:
        for above in [0,1]:
            sub = [d for d in data if d[kind] and (kind!='cold_ms' or int(d['bounded'])) and int(d['stock_rows'])==above]
            print(kind, 'p>=128' if above else 'p<128', 'rows faster', sum(float(d[kind]) < float(d['table_ms']) for d in sub), '/', len(sub))

for path in sys.argv[1:]:
    score(path)
