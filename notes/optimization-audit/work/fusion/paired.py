"""Run from this directory with old and new R library paths."""
import csv
import os
import subprocess
import sys
from contextlib import ExitStack

with ExitStack() as stack:
    procs = [
        stack.enter_context(subprocess.Popen(
            ["Rscript", "bench.R", "--paired"],
            env=dict(os.environ, R_LIBS=path, OPENBLAS_NUM_THREADS="1"),
            text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )) for path in sys.argv[1:3]
    ]
    def read(p):
        s = p.stdout.readline().strip()
        assert s
        return s

    def advance(p):
        print("go", file=p.stdin, flush=True)
        return read(p)

    assert read(procs[0]) == read(procs[1])
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("kind n p r weighted workers old_ms new_ms old_error new_error".split())
    for i in range(156):
        for p in procs:
            if i % 4 == 0:
                print("go", file=p.stdin, flush=True)
            assert advance(p) == "ready"
        rows = {}
        for j in ([0, 1] if (i + i // 4) % 2 else [1, 0]):
            rows[j] = advance(procs[j]).split(",")
        a, b = rows[0], rows[1]
        assert a[:6] == b[:6]
        out.writerow(a[:6] + [a[6], b[6], a[7], b[7]])
    assert all(p.wait() == 0 for p in procs)
