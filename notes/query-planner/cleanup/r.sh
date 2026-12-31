#!/usr/bin/env bash
set -eu
base=$(realpath "$1")
new=$(realpath "$2")
cd "$(dirname "$0")"
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
R_LIBS="$new" taskset -c 2 Rscript r.R save "$work/new.rds"
for w in 1 4; do
    OMP_NUM_THREADS=1 XTX_WORKERS=$w R_LIBS="$base" taskset -c 2 Rscript r.R compare "$work/new.rds" > r-$w.csv
done
echo "build,warm_peak_kib,after_peak_kib" > r-memory.csv
for build in base new; do
    printf '%s,' "$build" >>r-memory.csv
    OMP_NUM_THREADS=1 R_LIBS="${!build}" taskset -c 2 Rscript r-memory.R >>r-memory.csv
done
