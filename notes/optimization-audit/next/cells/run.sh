#!/bin/sh
# From repository root, with a fresh scratch directory.
set -eu
p=$(dirname "$0")
d=$(realpath "${1:?scratch directory}")
taskset -c 6,14 sh "$p/build.sh" "$d"
export R_LIBS="$d/lib" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 6 Rscript "$p/sweep.R" >"$d/results.csv"
for f in loops repeat; do
    taskset -c 6 Rscript "$p/loops.R" "$d/results.csv" >"$d/$f.csv"
done
python3 "$p/score.py" "$d"
