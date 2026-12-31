#!/usr/bin/env bash
# Pass the installed integrated R library directory.
set -eu
export R_LIBS="$(realpath "$1")" OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
cd "$(dirname "$0")"
for w in 1 4; do
    export OMP_NUM_THREADS="$w"
    taskset -c 8-11 Rscript probe.R > "worker-$w.csv"
    taskset -c 8-11 Rscript -e 'source("probe.R"); source("record.R"); record_patch(); cat("build,n,p,mode,us\n"); set.seed(38); for(case in cases)run(case[1L],case[2L],"record")' > "record-$w.csv"
done
Rscript -e 'library(XtX); X <- matrix(rnorm(32768*32),32768); invisible(design_fuse({crossprod(X)})); tracemem(X); path <- tempfile(); Rprofmem(path,threshold=1e6); invisible(design_fuse({crossprod(X)})); Rprofmem(NULL); print(grep("^[0-9]", readLines(path),value=TRUE))'
