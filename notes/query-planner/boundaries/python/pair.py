"""Compare two isolated builds on the same CPUs, alternating batches."""
from pathlib import Path
from statistics import median
import csv, os, subprocess, sys, sysconfig

root = Path(sys.argv[1]).resolve()
site = sysconfig.get_path("purelib")
children = [subprocess.Popen([sys.executable, "-S", str(Path(__file__).with_name("timing.py")), "pipe"],
                            env=dict(os.environ, PYTHONPATH=f"{root/tag}:{site}"),
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
            for tag in ("before","after")]


def call(i, mode):
    child = children[i]
    print(mode, file=child.stdin, flush=True)
    return float(child.stdout.readline())


write=csv.writer(sys.stdout,lineterminator="\n").writerow
write("n p path before_us after_us before_KiB after_KiB".split())
for n,p in [(128,8),(32768,32)]:
    for k in 'borrow copy barrier project trace stack capture'.split():
        samples = [[],[]]
        for i in range(24):
            for j in (i%2,1-i%2):
                samples[j].append(call(j,k))
        write([n,p,k,*[round(median(s),3) for s in samples],*[round(call(j,'peak '+k),3) for j in (0,1)]])
        sys.stdout.flush()
    for j in range(2):
        assert call(j,'next')==1
for p in children:
    p.stdin.close()
    assert p.wait()==0
