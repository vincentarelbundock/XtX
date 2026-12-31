"""Alternate R workloads every four executions. Supply the isolated root."""
import csv, os, subprocess, sys
from pathlib import Path
from statistics import median

root = Path(sys.argv[1]).resolve()
children = [subprocess.Popen(["Rscript",str(Path(__file__).with_suffix(".R")),str(root),b,"1"],
    env=dict(os.environ,R_LIBS=str(root/b/"lib"),OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="4",OMP_WAIT_POLICY="PASSIVE"),
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) for b in ("base","new")]


def send(i,cmd):
    p = children[i]
    print(cmd,file=p.stdin,flush=True)
    return float(p.stdout.readline())


out = csv.writer(sys.stdout,lineterminator="\n")
out.writerow("n threads case base_ms new_ms ratio".split())
for n in (100003,30003):
    for threads in (1,4):
        for kind in ("numeric","integer","panel"):
            cmd = f"{n} {threads} {kind}"
            assert send(0,cmd) == send(1,cmd)
            samples = [[],[]]
            for j in range(24):
                for i in (j%2,1-j%2):
                    samples[i].append(send(i,"sample"))
            a,b = map(median,samples)
            out.writerow([n,threads,kind,a,b,round(b/a,4)])
            sys.stdout.flush()
for p in children:
    p.stdin.close()
    assert p.wait()==0
