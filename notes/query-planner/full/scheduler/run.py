"""Warm paired complete-graph comparisons from repository root."""
import csv
import os
from pathlib import Path
from statistics import median
from subprocess import PIPE, Popen
import sys
import sysconfig

here = Path(__file__).resolve().parent
base, candidate, rbase, rcandidate, dest = map(Path,sys.argv[1:])
dest.mkdir(parents=True,exist_ok=True)
designs = {"tiny":128, "dense":4097, "wide":129, "numeric":20003, "slope":70003,
           "crossed":16003, "hybrid":30003, "factors":30003}
modes = "full diag near random diag_near diag_random overlap full_live weighted invalid"
pairs = int(os.environ.get("PAIRS",5))
batch = int(os.environ.get("BATCH",2))
memory = bool(os.environ.get("RSS"))


def start(host, new):
    env = dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="4",OMP_WAIT_POLICY="PASSIVE")
    if host == "r":
        env["R_LIBS"] = str(rcandidate if new else rbase)
        cmd = ["Rscript",str(here/"graph.R")]
    else:
        tree = candidate if new else base
        env["PYTHONPATH"] = f"{tree}/src:{tree}/tests:{sysconfig.get_path('purelib')}"
        cmd = [sys.executable,"-S",str(here/"graph.py")]
    return Popen(cmd,env=env,stdin=PIPE,stdout=PIPE,text=True)


def exchange(proc, msg):
    print(msg,file=proc.stdin,flush=True)
    answer = proc.stdout.readline().strip()
    if not answer:
        raise RuntimeError(f"{msg} gave no output")
    return answer


for host in os.environ.get("HOSTS","python r").split():
    procs = [start(host,new) for new in (False,True)]
    with (dest/f"{host}.csv").open("w") as file:
        writer = csv.writer(file,lineterminator="\n")
        columns = "design n p request threads base_plan new_plan ".split()
        if memory:
            writer.writerow(columns + "base_peak base_rise new_peak new_rise".split())
        else:
            writer.writerow(columns + ["base_ms","new_ms","ratio"] +
                            (["base_minor_faults","new_minor_faults"] if host=="python" else []))
        for kind in os.environ.get("DESIGNS"," ".join(designs)).split():
            n = designs[kind]
            p,q = [int(exchange(proc,f"build {kind} {n}")) for proc in procs]
            assert p == q
            for mode in os.environ.get("MODES",modes).split():
                for t in (1,4):
                    cmd = f"case {mode} {t}"
                    plan = [exchange(proc,cmd) for proc in procs]
                    if memory:
                        rss = [exchange(p,"memory").split() for p in procs]
                        writer.writerow([kind,n,p,mode,t,*plan,*rss[0],*rss[1]])
                        file.flush()
                        continue
                    times,faults = [[],[]],[[],[]]
                    for j in range(pairs):
                        for k in (j%2,1-j%2):
                            elapsed,pages = map(float,exchange(procs[k],batch).split())
                            times[k].append(elapsed)
                            faults[k].append(pages)
                    a,b = map(median,times)
                    writer.writerow([kind,n,p,mode,t,*plan,round(a,6),round(b,6),round(b/a,4)] +
                                    (list(map(median,faults)) if host=="python" else []))
                    file.flush()
            print(host,kind,p,flush=True)
    for proc in procs:
        proc.stdin.close()
        assert proc.wait() == 0
