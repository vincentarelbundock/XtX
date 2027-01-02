"""Linux probe for the NumPy OpenBLAS wheel used in this study. Run from repo root."""
import ctypes
from pathlib import Path
import sys
from time import perf_counter_ns

sys.path.insert(0, "notes/architecture/study")
import fit  # Parses the worker CLI and sets thread limits before importing NumPy.
import numpy as np
from formulaic import model_matrix
import XtX


def samples():
    return {p.parent.name: int(p.read_text().split()[0])
            for p in Path("/proc/self/task").glob("*/schedstat")}


def batch():
    start = perf_counter_ns()
    for _ in range(10):
        products(b, True)
    return (perf_counter_ns() - start) / 1e6


assert Path(XtX._core.__file__).is_relative_to(Path(".arch/study/candidate").resolve())
lib = next(line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
           if "/numpy.libs/" in line and "openblas" in line)
print("OpenBLAS", ctypes.CDLL(lib).scipy_openblas_get_num_threads64_(),
      "XtX", XtX.options()["threads"])
data, y, a, offset = fit.inputs()
X = model_matrix("~ x + f + g", data, materializer=XtX.FormulaicMaterializer)
products = fit.evaluator(X, y, a, offset)
b = np.zeros(X.shape[1])
before = samples()
z = products(b, True)
new = samples().keys() - before.keys()
first = batch()
np.linalg.solve(z["hessian"], z["gradient"])
start = samples()
second = batch()
end = samples()
print(f"Batch ms before {first:.1f}, after {second:.1f}")
for tid in start.keys() & end.keys():
    ms = (end[tid] - start[tid]) / 1e6
    if ms > 1:
        print(tid, f"{ms:.1f} CPU ms", "new at first product" if tid in new else "existing")
