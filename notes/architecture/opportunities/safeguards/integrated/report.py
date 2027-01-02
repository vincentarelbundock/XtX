import sys
from collections import defaultdict
from statistics import median
times = defaultdict(list)
refs = {}
for line in sys.stdin:
    lang,t,arm,name,ref,*ms=line.split()
    assert refs.setdefault((lang,name),float(ref)) == float(ref)
    times[lang,t,name,arm].extend(map(float,ms))
print('host threads operation base_ms test_ms ratio')
for l,t,n,b in times:
    if b != 'base': continue
    a = times[l,t,n,b]
    z = times[l,t,n,sys.argv[1]]
    if len(z) != len(a):continue
    print(l,t,n,'%.4f %.4f %.3f' % (median(a),median(z),median(z)/median(a)))
