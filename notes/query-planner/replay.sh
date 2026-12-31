#!/bin/sh
# Run from notes/query-planner. Supply a new directory. Archived CSVs
# remain intact. Choose affinity externally where supported.
set -eu
mkdir "$1"
d=$(cd "$1" && pwd)
sh build.sh "$d"
export OPENBLAS_NUM_THREADS=1 R_LIBS="$d/lib"
OMP_NUM_THREADS=1 Rscript checks.R
OMP_NUM_THREADS=4 Rscript bench.R >"$d/results.csv"
OMP_NUM_THREADS=4 Rscript graph.R >"$d/native.csv"
OMP_NUM_THREADS=4 Rscript graph.R >"$d/repeat.csv"
OMP_NUM_THREADS=1 Rscript graph.R >"$d/controlled.csv"
OMP_NUM_THREADS=8 Rscript holdout.R >"$d/holdout.csv"
OMP_NUM_THREADS=8 Rscript holdout.R >"$d/holdout-repeat.csv"
OMP_NUM_THREADS=1 Rscript holdout.R >"$d/holdout-controlled.csv"
OMP_NUM_THREADS=8 Rscript diagnostic.R >"$d/diagnostic.csv"
OMP_NUM_THREADS=1 Rscript diagnostic.R >"$d/single-blas.csv"
for study in stress controls fit; do
    OMP_NUM_THREADS=4 Rscript "$study.R" >"$d/$study.csv"
done
cp score.R summarize.R policy.R "$d/"
cd "$d"
Rscript score.R results.csv native.csv repeat.csv
Rscript summarize.R
