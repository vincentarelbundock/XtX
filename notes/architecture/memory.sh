#!/usr/bin/env bash
# Run each host with less virtual memory than the unrequested Hessian
# would need (4.29 GiB). Eight rows suffice to test output selection.
ulimit -c 0
set -euo pipefail
ulimit -v 3145728
export R_LIBS="$PWD/.arch/lib" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RECIPE='z = project(X, b)
output v = sum(z)
output g = transpose(X, z)
output H = contract(X, z, X)'
Rscript - <<'R'
options(xtx.threads = 1L)
library(XtX)
p <- 24000L
step <- XtX:::xtx_prepare_rows(Sys.getenv("RECIPE"), matrix(1, 8L, p))
b <- rep(1, p)
stopifnot(identical(step(b = b, outputs = "v"), list(v = 8 * p)),
          identical(step(b = b, outputs = "g"), list(g = rep(8 * p, p))))
cat("R", grep("^VmHWM:", readLines("/proc/self/status"), value = TRUE), "\n")
R
python/.venv/bin/python - <<'PY'
import os
from pathlib import Path
import numpy as np
import XtX
from XtX._prepared import prepare

XtX.options(threads=1)
p = 24000
step = prepare(os.environ["RECIPE"], np.ones((8, p)))
b = np.ones(p)
assert step(b=b, outputs="v") == {"v": 8. * p}
result = step(b=b, outputs="g")
assert list(result) == ["g"]
np.testing.assert_array_equal(result["g"], np.full(p, 8. * p))
print("Python", next(s for s in Path("/proc/self/status").read_text().splitlines() if s.startswith("VmHWM:")))
PY
