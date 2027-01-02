#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"/..
if [[ -n ${XTX_ENV:-} ]]; then source "$XTX_ENV"; fi
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1
printf 'variant\torder\tcase\tn\tp\tg\tmedian_us\tsha256\n' > review/simd-raw.tsv
taskset -c 4 python -S - <<'PY' >> review/simd-raw.tsv
import os, subprocess, sys
procs=[]
for rev in ("after","noSIMD"):
    env=dict(os.environ,PYTHONPATH=f"{os.getcwd()}/{rev}/python/src:"+os.environ["PYTHONPATH"])
    procs.append(subprocess.Popen([sys.executable,"-S","review/simd.py",rev],stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env,text=True))
while True:
    ready=[proc.stdout.readline().strip() for proc in procs]
    if ready==["",""]:break
    assert ready==["ready","ready"], ready
    for order,i in enumerate((0,1,1,0)):
        proc=procs[i]
        print(order,file=proc.stdin,flush=True)
        print(proc.stdout.readline().strip(),flush=True)
for proc in procs:
    assert proc.wait()==0
PY
python -S review/simd-report.py > review/simd.tsv
