import csv
def read(name):
    with open(name+'.csv') as f:
        return list(csv.DictReader(f))
for x,y,a,b in zip(*(read(v) for v in ('base','new','base-second','new-second')),strict=True):
    for k in ('case','n','levels','p','threads','digest'):
        assert x[k]==y[k]==a[k]==b[k], (x,y,a,b)
    print(x['case'],x['levels'],x['threads'],*(d['ms'] for d in (x,y,a,b)))
