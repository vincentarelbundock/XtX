"""A block with no score. Use the same code with main and the draft."""
import os
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from formulaic import model_matrix

import XtX

threads = int(os.environ["OMP_NUM_THREADS"])
XtX.options(threads=threads)
print("Python", XtX.__file__, "threads", threads, file=sys.stderr)
i = np.arange(200000)
data = pd.DataFrame(dict(x=np.sin(i / 17), f=pd.Categorical(i % 20)))
X = model_matrix("~ x + f", data, materializer=XtX.FormulaicMaterializer)
M = np.asarray(X)
b = np.linspace(-.3, .5, M.shape[1])
want = np.exp(M @ b)
ref = dict(total=want.sum(), gram=M.T @ (want[:, None] * M))
print("revision\tlang\tthreads\tround\toutput\tms\tmax_scaled_error")
for j in range(-1, 32):
    for key in ref if j % 2 else reversed(ref):
        start = perf_counter()
        with XtX.design_fuse() as out:
            w = np.exp(X @ b)
            if key == "total":
                out.output(total=np.sum(w))
            else:
                out.output(gram=X.T @ (w[:, None] * X))
        ms = 1000 * (perf_counter() - start)
        err = np.max(np.abs(out[key] - ref[key]) / (1 + np.abs(ref[key])))
        assert np.shape(out[key]) == np.shape(ref[key]) and err < 1e-9
        if j > 0:
            print(os.environ["BUILD"], "Python", threads, j, key, ms, err, sep="\t")
