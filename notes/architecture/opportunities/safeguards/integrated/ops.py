import os
from time import perf_counter_ns
import numpy as np
import pandas as pd
from formulaic import model_matrix
import XtX

assert XtX._core.__file__.startswith(os.environ['XTX_EXPECT']+'/')
XtX.options(threads=int(os.environ['XTX_THREADS']))
n = 200000
i = np.arange(n)
rng = np.random.default_rng(11)
u = rng.integers(-20,21,n).astype(float)
data = pd.DataFrame(dict(f=pd.Categorical(rng.integers(100,size=n)), g=pd.Categorical(rng.integers(30,size=n))))
def measure(name, call):
    ref = call()
    times = []
    for _ in range(13):
        start = perf_counter_ns()
        got = call()
        times.append((perf_counter_ns()-start)/1e6)
        np.testing.assert_array_equal(got, ref)
    print(name, float(np.sum(ref)), *times)
for label, form in [('single','~ f'),('cross','~ f + g')]:
    X = model_matrix(form,data,materializer=XtX.FormulaicMaterializer)
    measure(label+'_sum',lambda:X.sum(axis=0))
    measure(label+'_gram',lambda:X.crossprod())
    measure(label+'_weighted',lambda:X.crossprod(weights=u))
    measure(label+'_score',lambda:X.T @ u)
A = rng.integers(-20,21,(32,n)).astype(float).T
X = XtX.from_array(A)
measure('dense_sum',lambda:X.sum(axis=0))
measure('dense_score',lambda:X.T @ u)
A = A.copy(order='F')
A[1::2] = -A[::2]
X = XtX.from_array(A)
measure('cancel_sum',lambda:X.sum(axis=0))
ones = np.ones(n)
measure('cancel_score',lambda:X.T @ ones)
