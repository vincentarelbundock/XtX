#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"/..
if [[ -n ${XTX_ENV:-} ]]; then source "$XTX_ENV"; fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
taskset -c 7 python -S - <<'PY'
import csv, os, subprocess, sys
from statistics import median
with open("review/retry-diag-raw.tsv","w") as fout, open("review/retry-diag.tsv","w") as summary:
    print("switch","variant","order","case","n","p","K","median_us","sha256",sep="\t",file=fout)
    print("switch","case","n","p","K","candidate_us","disabled_us","disabled_over_candidate","first_ratio","second_ratio",sep="\t",file=summary)
    for switch in ("retryAll","generalDiag"):
        procs=[]
        for variant in ("after",switch):
            env = dict(os.environ,PYTHONPATH=f"{os.getcwd()}/{variant}/python/src:"+os.environ["PYTHONPATH"])
            procs.append(subprocess.Popen([sys.executable,"-S","review/retry-diag.py",switch,variant],stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env,text=True))
        while True:
            state = [p.stdout.readline().strip() for p in procs]
            if state == ["",""]: break
            assert state == ["ready","ready"], state
            res=[]
            for order,i in enumerate((0,1,1,0)):
                p=procs[i]
                print(order,file=p.stdin,flush=True)
                line=p.stdout.readline().strip()
                print(line,file=fout,flush=True)
                res.append(line.split("\t"))
            assert len({r[-1] for r in res}) == 1
            assert len({tuple(r[3:7]) for r in res}) == 1
            a,b,c,d=(float(row[7]) for row in res)
            on,off=median((a,d)),median((b,c))
            print(switch,*res[0][3:7],round(on,2),round(off,2),round(off/on,3),round(b/a,3),round(c/d,3),sep="\t",file=summary,flush=True)
        for p in procs: assert p.wait()==0
PY
