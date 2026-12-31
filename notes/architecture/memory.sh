#!/usr/bin/env bash
# Run each host with less virtual memory than the unrequested Hessian
# would need (4.29 GiB). Eight rows suffice to test output selection.
ulimit -c 0
set -euo pipefail
ulimit -v 3145728
export R_LIBS="$PWD/.arch/lib" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
Rscript - <<'R'
options(xtx.threads = 1L)
library(XtX)
p <- 24000L
products <- function(X, b) {
    z <- as.vector(X %*% b)
    list(v = sum(z), g = crossprod(X, z), H = crossprod(X, X * z))
}
step <- XtX:::xtx_prepare_rows(products, matrix(1, 8L, p))
b <- rep(1, p)
stopifnot(identical(step(b = b, outputs = "v"), list(v = 8 * p)),
          identical(step(b = b, outputs = "g"), list(g = rep(8 * p, p))))
cat("R", grep("^VmHWM:", readLines("/proc/self/status"), value = TRUE), "\n")
R
python/.venv/bin/python notes/architecture/memory.py
