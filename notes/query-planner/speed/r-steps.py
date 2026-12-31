"""Usage: python3 r-steps.py /path/to/base/library /path/to/test/library >result.csv"""
import csv, os, subprocess, sys
from pathlib import Path
from statistics import median

def start(lib):
    env = dict(os.environ, R_LIBS=lib, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    return subprocess.Popen(["Rscript", str(Path(__file__).with_suffix(".R"))], env=env,
                            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)

def send(p,s):
    print(s,file=p.stdin,flush=True)
    return p.stdout.readline().strip()

children=[start(lib) for lib in sys.argv[1:]]
out=csv.writer(sys.stdout,lineterminator="\n")
out.writerow(["input","rows","nodes"]+[label+"_"+step+"_us" for label in ("base","test")
                                     for step in ("capture","flatten","replan")])
for n in [503,100003]:
    for k in [1,8,80]:
        for kind in ["alias","equal","distinct"]:
            if k==1 and kind!="alias": continue
            for p in children:
                assert send(p,f"{kind} {n} {k}")=="ok"
            samples=[[],[]]
            for j in range(11):
                for i in (j%2,1-j%2):
                    samples[i].append([float(t) for t in send(children[i],"sample").split()])
            out.writerow([kind,n,k]+[round(median(x),3) for times in samples for x in zip(*times)])
            sys.stdout.flush()
for p in children:
    p.stdin.close()
    assert p.wait()==0
