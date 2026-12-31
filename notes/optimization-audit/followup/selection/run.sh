#!/bin/sh
set -eu
work=${1:?empty scratch directory}
export OPENBLAS_NUM_THREADS=1 R_LIBS="$work/lib"
export OMP_NUM_THREADS=1
if ! test -d "$work/lib/XtX"; then
    sh ../../thresholds/selection/build.sh ../../../../r "$work"
fi
for t in 1 2; do
    OMP_NUM_THREADS=$t Rscript compare.R "$work/batches$t.csv" "$work/results$t.csv"
done
for name in batches results; do
    cat "$work/${name}1.csv" > "$work/$name.csv"
    tail -n +2 "$work/${name}2.csv" >> "$work/$name.csv"
done
Rscript score.R "$work/results.csv" "$work/policies.csv"
