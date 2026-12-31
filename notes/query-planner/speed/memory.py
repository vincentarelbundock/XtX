"""Measure process RSS and Python-visible allocations separately."""
import csv, ctypes, gc, sys, tracemalloc
import numpy as np
import XtX

rss = ctypes.CDLL(sys.argv[1])
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow("n p order threads mode peak_MiB rise_MiB traced_peak_bytes".split())


def run(mode):
    if mode == "eager":
        return x.T @ x
    with XtX.design_fuse() as f:
        a = f.input(x)
        g = a.T @ a
        f.output(y=g if mode == "full" else np.diag(g))
    return f["y"]


for t in (1, 4):
    XtX.options(threads=t)
    for n, p in ((500, 2048), (32768, 32)):
        for order in "CF":
            x = np.array(np.random.default_rng(38).normal(size=(n,p)), order=order)
            np.testing.assert_array_equal(run("full"), run("eager"))
            np.testing.assert_allclose(run("diag_only"), np.diag(run("eager")))
            for mode in ("eager", "full", "diag_only"):
                gc.collect()
                m = (ctypes.c_double*2)()
                rss.begin_rss()
                y = run(mode)
                rss.end_rss(m)
                del y
                tracemalloc.start()
                y = run(mode)
                writer.writerow([n,p,order,t,mode,*m,tracemalloc.get_traced_memory()[1]])
                tracemalloc.stop()
                del y
