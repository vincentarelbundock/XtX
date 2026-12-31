#!/usr/bin/env bash
# Use isolated builds named base and new as in ../guard/build.sh.
set -eu
root=$(realpath "$1")
dir=notes/query-planner/guard
host=$2
build=$3
round=$4
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
for t in 1 4; do
    export OMP_NUM_THREADS=$t
    out="$root/guard-$host-$t-$round-$build.csv"
    if [ "$host" = py ]; then
        sed '/^import XtX as xt/a from XtX._diagonals import gram_diagonal\nfrom XtX._design import quadratic_diagonal
             s/xt\.gram_diagonal/gram_diagonal/g;s/xt\.quadratic_diagonal/quadratic_diagonal/g' "$dir/workloads.py" > "$root/guard.py"
        taskset -c 4-7 python/.venv/bin/python "$root/guard.py" "$root" "$build" "$t" "$out"
    else
        sed '1a gram_diagonal <- XtX:::gram_diagonal\nquadratic_diagonal <- XtX:::quadratic_diagonal' "$dir/workloads.R" > "$root/guard.R"
        R_LIBS="$root/$build/lib" taskset -c 0-3 Rscript "$root/guard.R" "$root" "$build" "$t" "$out"
    fi
done
