import csv, sys, statistics, collections
data=collections.defaultdict(lambda:collections.defaultdict(list))
with open(sys.argv[1]) as f:
    for row in csv.reader(f):
        if row[0]=='build': continue
        data[tuple(row[2:10])][row[0]].append(float(row[11]))
out=csv.writer(sys.stdout,lineterminator='\n')
policies=['current','direct','runs']
out.writerow(['op','n','levels','layout','base','workers','hits','blocks']+[p+'_ms' for p in policies])
for case, times in data.items():
    assert all(len(times[p])==6 for p in policies)
    out.writerow(list(case)+[round(statistics.median(times[p]),7) for p in policies])
