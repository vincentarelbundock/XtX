#!/bin/sh
set -eu
p=$(dirname "$0")
out=${3:?fresh directory}
mkdir -p "$out"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_PROC_BIND=true
for v in oldA newA newB oldB; do
    case $v in old*) export R_LIBS="$1";; *) export R_LIBS="$2";; esac
    taskset -c 0-3 Rscript "$p/selected.R" > "$out/$v.csv"
done
