#!/usr/bin/env bash
# Direct C regression for a validated row view. Run from the repository
# root against a matching installed XtX library on Linux.
ulimit -c 0
set -euo pipefail
root=$(pwd)
export R_LIBS=$(realpath "${1:?supply an R library containing XtX}")
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
lib="$R_LIBS/XtX/libs/XtX.so"
test -f "$lib"
mkdir -p .arch/metadata
work=$(mktemp -d .arch/metadata/diagonal.XXXXXX)
cp notes/architecture/metadata/diagonal.c "$work/"
cd "$work"
PKG_CPPFLAGS="-I$root/c/include" PKG_LIBS="$lib" R CMD SHLIB diagonal.c
Rscript --vanilla - <<'RS'
suppressPackageStartupMessages(library(XtX))
stopifnot(startsWith(find.package("XtX"), Sys.getenv("R_LIBS")))
dll <- dyn.load("diagonal.so")
check <- getNativeSymbolInfo("check_diagonal", dll)
A <- rbind(c(1,0), c(0,1), c(-1,-1))[c(1,2,3,1,3,1), ]
X <- cbind(A, A * c(2,4,8,1,2,3))
expected <- cbind(colSums(X^2), colSums(c(1,2,3,-2,4,5) * X^2))
for (t in c(1L, 4L)) {
    options(xtx.threads = t)
    got <- .Call(check, t)
    print(got)
    stopifnot(identical(got, expected))
}
RS
