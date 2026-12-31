#!/bin/sh
# Pass absolute paths to installations before and after the change, then an output directory.
set -eu
p=$(dirname "$0")
out=${3:?output directory}
mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1
for v in oldA newA newB oldB; do
  case $v in old*) export R_LIBS="$1";; *) export R_LIBS="$2";; esac
  OMP_NUM_THREADS=1 taskset -c 1 Rscript "$p/repeated.R" >"$out/$v.csv"
done
for v in old new; do
  case $v in old) export R_LIBS="$1";; new) export R_LIBS="$2";; esac
  OMP_NUM_THREADS=4 taskset -c 0-3 Rscript "$p/solve.R" >"$out/$v-solve.csv"
done
