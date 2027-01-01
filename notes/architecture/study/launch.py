import os, subprocess, signal, time, sys
from pathlib import Path

def busy(group=None):
    ps=subprocess.check_output(["ps","-eo","pgid=,pcpu=,comm="],text=True)
    for line in ps.splitlines():
        gid,cpu,command=line.split(None,2)
        if int(gid) in (os.getpgrp(),group) or float(cpu)<35:
            continue
        if command in ("R","Rscript","pytest","cc1","cc1plus","rustc") or command.startswith("python"):
            return True
    return False
ROOT=Path('.arch/study').absolute()
HERE=Path(__file__).resolve().parent
PY=str(Path('python/.venv/bin/python').absolute())

def run(build, cmd, threads, blas=1, cpus=None, extra=None):
    if cpus is None:
        cpus = os.environ.get('XTX_BENCH_CPUS', '0,2,4,6')
    home = ROOT/build
    env = dict(PYTHONPATH=str(home/'src/python/src'), R_LIBS=str(home/'lib'),
               XTX_EXPECT=str(home), MALLOC_ARENA_MAX="2", OMP_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS=str(blas), MKL_NUM_THREADS=str(blas), BLIS_NUM_THREADS=str(blas))
    env.update(extra or {})
    cmd=['taskset','-c',cpus,*map(str,cmd)]
    deadline=time.monotonic()+900
    while time.monotonic()<deadline:
        if busy():
            time.sleep(3)
            continue
        print("Starting",build,*cmd[4:],flush=True)
        with open(".arch/study/output","w") as log, open(".arch/study/stderr","a") as err:
            p=subprocess.Popen(cmd,start_new_session=True,env=dict(os.environ,**env),stdout=log,stderr=err)
            while p.poll() is None:
                if busy(p.pid) and p.poll() is None:
                    print("Pausing because of other jobs",flush=True)
                    os.killpg(p.pid,signal.SIGTERM)
                    p.wait()
                    break
                try: p.wait(timeout=1)
                except subprocess.TimeoutExpired: pass
            else:
                if p.returncode: sys.exit(p.returncode)
                return Path(".arch/study/output").read_text()
    sys.exit(2)
