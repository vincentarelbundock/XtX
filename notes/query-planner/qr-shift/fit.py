"""Full fits, same inputs and independent pivot reference as fit.R."""
import csv, resource, sys, warnings
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import scipy.linalg
from _frames import design_matrix
import XtX

mode, folder = sys.argv[1:]
out = csv.writer(sys.stdout,lineterminator="\n")
out.writerow("mode workers name rank pivot_ok centered time_ms coef_err resid_err warnings peak_KiB".split())
for workers in [1,4]:
    XtX.options(threads=workers)
    for path in sorted(Path(folder).glob("*.csv")):
        kind, width, n, perm = path.stem.split("-")
        p = int(width)
        extra = kind in ["near","alias"]
        L = p//2 - extra
        d = pd.read_csv(path)
        d["f"] = pd.Categorical(d.f,categories=[f"L{i+1:03d}" for i in range(L)])
        y = d.y.to_numpy()
        formula = "~ f" + (" + b" if p%2 else "") + (" + u + z" if extra else "") + " + f:x"
        X = np.asarray(design_matrix(formula,d))
        assert X.shape[1] == p
        keep = np.fromstring(path.with_suffix(".txt").read_text().splitlines()[0],sep=",",dtype=int)
        q0,r0 = np.linalg.qr(X[:,keep])
        b0 = scipy.linalg.solve_triangular(r0,q0.T@y)
        e0 = y-q0@(q0.T@y)
        with warnings.catch_warnings(record=True) as w:
            times = []
            centered = 0
            for _ in range(5):
                D = design_matrix(formula,d)
                start = perf_counter()
                q = XtX.qr(D)
                coef = q.coef(y)
                times.append((perf_counter()-start)*1e3)
                centered += q._centered is not None
            pivot_ok = np.array_equal(q.pivot[:q.rank],keep)
            b_err = np.max(np.abs(coef[keep]-b0)/(1+np.abs(b0)))
            e_err = np.max(np.abs(q.resid(y)-e0))
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        out.writerow([mode,workers,path.stem,q.rank,pivot_ok,centered,np.median(times),b_err,e_err,len(w),peak])
