"""Interleave complete calls from two persistent, single-library runtimes."""
import csv
import os
import sys
import sysconfig
from pathlib import Path
from statistics import median
from subprocess import PIPE, Popen

here = Path(__file__).resolve().parent
pybase, pynew, rbase, rnew, dest = map(Path, sys.argv[1:])
dest.mkdir(parents=True, exist_ok=True)
cases = [
    (20003,32,1,31,"first","ready"),
    (20003,32,1,31,"all","ready"),
    (20003,32,16,16,"all","ready"),
    (20003,32,32,0,"all","ready"),
    (20003,32,64,0,"all","ready"),
    (1000,128,128,0,"all","ready"),
    (20003,32,1,31,"none","ready"),
    (20003,32,1,31,"all","late"),
    (150,8,2,2,"all","ready"),
]
paired = int(os.environ.get("PAIRS",9))
if os.environ.get("SPLIT"):
    cases = cases[:3]


def start(host, new):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="4", OMP_WAIT_POLICY="PASSIVE")
    if host == "r":
        env["R_LIBS"] = str(rnew if new else rbase)
        cmd = ["Rscript",str(here / "graph.R")]
    else:
        tree = pynew if new else pybase
        env["PYTHONPATH"] = f"{tree}/src:{tree}/tests:{sysconfig.get_path('purelib')}"
        cmd = [sys.executable, "-S", str(here / "graph.py")]
    return Popen(cmd,env=env,stdin=PIPE,stdout=PIPE,text=True)


def exchange(proc, s):
    print(s,file=proc.stdin,flush=True)
    answer = proc.stdout.readline().strip()
    if not answer:
        raise RuntimeError(f"{s} gave no output")
    return answer


for host in os.environ.get("HOSTS","python r").split():
    procs = [start(host, new) for new in (False, True)]
    batch = 3 if host == "r" else 2
    with (dest / f"{host}.csv").open("w") as file:
        writer = csv.writer(file,lineterminator="\n")
        writer.writerow("n p qa qb squares state weighted threads base_steps base_own base_declines new_steps new_own new_declines base_ms new_ms ratio".split() + (["base_faults","new_faults"] if host == "python" else []))
        for n,p,qa,qb,mode,state in cases+([] if os.environ.get("SPLIT") else [(4097,32,1,31,"all","decline")]):
            for weighted in ([1] if state == "decline" else [0,1]):
                for threads in (1,4):
                    cmd = f"case {n} {p} {qa} {qb} {mode} {weighted} {threads} {state}"
                    trace = [list(map(int,exchange(proc,cmd).split())) for proc in procs]
                    if mode != "none":
                        expected = 1 + int(qb > 0 and mode == "all")
                        assert trace[1] == [1,expected,int(state=="decline")], (cmd,trace)
                    if mode == "none":
                        assert trace[1][1] == 0
                    times = [[],[]]
                    faults = [[],[]]
                    for r in range(paired):
                        for k in (r % 2, 1-r % 2):
                            line = exchange(procs[k],batch).split()
                            times[k].append(float(line[0]))
                            if host == "python":
                                faults[k].append(float(line[1]))
                    base,new = map(median,times)
                    writer.writerow([n,p,qa,qb,mode,state,weighted,threads,*trace[0],*trace[1],
                                     round(base,5),round(new,5),round(new/base,4)] + (list(map(median,faults)) if host == "python" else []))
                    file.flush()
                    print(host,cmd,trace,round(base,3),round(new,3),round(new/base,3),flush=True)
    for proc in procs:
        proc.stdin.close()
        assert proc.wait() == 0
