"""Pair unscaled quadratics against the same tree with the sparse reader patch.

Run after quad-build.sh. Times exclude construction and include the call and return.
"""
import csv
import gc
import hashlib
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)


def worker(name, threads):
    import numpy as np
    import XtX

    assert Path(XtX._core.__file__).resolve().is_relative_to(Path(name).resolve())
    assert len(os.sched_getaffinity(0)) == threads
    XtX.options(threads=threads)
    assert XtX._core.max_threads() >= threads
    gc.disable()
    for layout, n, levels in [
            ("mixed", 40000, 16), ("interaction", 40000, 16),
            ("indicator", 512, 256), ("indicator", 2048, 256),
            ("contrast", 512, 96), ("contrast", 2048, 96),
            ("contrast", 2049, 96), ("contrast", 8192, 48)]:
        i = np.arange(1, n+1, dtype=np.int64)
        z = (7919*i) % 1000003
        x = ((z*z % 1000003) % 255 - 127) / 128
        f = i*37 % 100003 % levels
        blocks = [dict(names=["one"]), dict(names=["x"], values=[x])]
        dense = [np.ones(n), x]
        labels = [f"c{j}" for j in range(1, levels)]
        if layout == "contrast":
            # A dense real encoding makes the per-row quadratic expensive.
            j = np.arange(levels*(levels-1)).reshape(levels, levels-1)
            table = ((j*13 + j//7) % 31 - 15) / 16
            blocks.append(dict(names=labels, codes=f, encoding=table))
            dense.append(table[f])
        else:
            F = (f[:, None] == np.arange(1, levels)).astype(float)
            positions = np.arange(1, levels)
            blocks.append(dict(names=labels, codes=f, positions=positions))
            dense.append(F)
            if layout == "interaction":
                blocks.append(dict(names=["x"+c for c in labels], codes=f, positions=positions, values=[x]))
                dense.append(x[:, None]*F)
        D = XtX.from_blocks(blocks, n=n)
        p = D.p
        V = np.asfortranarray(((np.arange(p*p)*17 % 127 - 63) / 64).reshape(p, p))
        X = np.column_stack(dense)
        expected = ((X @ V)*X).sum(1)
        def call():
            return XtX.quadratic_diagonal(D, V)
        actual = call()
        np.testing.assert_array_equal(actual, expected)
        digest = hashlib.sha256(actual.tobytes()).hexdigest()
        print("ready", flush=True)
        for _ in range(2):
            order = input()
            call()
            elapsed = []
            for _ in range(7):
                t = perf_counter_ns()
                call()
                elapsed.append((perf_counter_ns()-t)/1e3)
            print(threads, layout, n, p, name, order, median(elapsed), digest, sep="\t", flush=True)


def run(alt):
    raw = []
    for threads, cpus in [(1,"2"), (4,os.environ.get("QUAD_CPUS","0,1,2,6"))]:
        jobs = []
        for variant in ("after",alt):
            env = dict(os.environ, PYTHONPATH=f"{ROOT}/{variant}/python/src:"+os.environ["PYTHONPATH"],
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", BLIS_NUM_THREADS="1",
                       OMP_NUM_THREADS=str(threads), OMP_WAIT_POLICY="PASSIVE", OMP_DYNAMIC="FALSE")
            jobs.append(subprocess.Popen(["taskset","-c",cpus,sys.executable,"-BS",__file__,variant,str(threads)],
                                         stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env))
        while True:
            ready = [job.stdout.readline().strip() for job in jobs]
            if ready == ["",""]:
                break
            assert ready == ["ready","ready"], ready
            for order, k in enumerate((0,1,1,0)):
                job = jobs[k]
                print(order, file=job.stdin, flush=True)
                raw.append(job.stdout.readline().strip().split("\t"))
            assert len({r[-1] for r in raw[-4:]}) == 1
        for job in jobs:
            assert job.wait() == 0
    with open(f"review/quad-{alt}-raw.tsv","w") as fp:
        out = csv.writer(fp,delimiter="\t",lineterminator="\n")
        out.writerow(["threads","layout","n","p","variant","order","median_us","sha256"])
        out.writerows(raw)
    with open(f"review/quad-{alt}.tsv","w") as fp:
        out = csv.writer(fp,delimiter="\t",lineterminator="\n")
        out.writerow(["threads","layout","n","p","after_us",alt+"_us","ratio","ratio_AB","ratio_BA"])
        for i in range(0, len(raw), 4):
            a,b,c,d = [float(row[6]) for row in raw[i:i+4]]
            out.writerow(raw[i][:4]+[round(x,3) for x in ((a+d)/2,(b+c)/2,(b+c)/(a+d),b/a,c/d)])


if __name__ == "__main__":
    if len(sys.argv) == 3:
        worker(sys.argv[1],int(sys.argv[2]))
    else:
        run(sys.argv[1] if len(sys.argv)>1 else "checkedQuad")
