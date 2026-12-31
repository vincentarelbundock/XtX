#!/bin/sh
set -eu
work=${1:?scratch directory after run.sh}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 R_LIBS="$work/protolib"
mkdir "$R_LIBS"
python3 prototype.py "$work"
MAKEFLAGS=-j2 R CMD INSTALL --no-byte-compile --no-docs --no-help -l "$R_LIBS" "$work/r"
for t in 1 2; do
    OMP_NUM_THREADS=$t Rscript compare.R "$work/probeBatches$t.csv" "$work/probe$t.csv" prototype
done
cat "$work/probe1.csv" > "$work/probe.csv"
tail -n +2 "$work/probe2.csv" >> "$work/probe.csv"
cat "$work/probeBatches1.csv" > "$work/probeBatches.csv"
tail -n +2 "$work/probeBatches2.csv" >> "$work/probeBatches.csv"
Rscript probe-summary.R "$work/probe.csv" "$work/probe-summary.csv"
