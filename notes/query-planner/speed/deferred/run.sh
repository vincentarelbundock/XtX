#!/usr/bin/env bash
# Pass two installed R library directories. Run with the same R version.
set -eu
base=$(realpath "$1")
new=$(realpath "$2")
cd "$(dirname "$0")"
work=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export OMP_NUM_THREADS=1
R_LIBS="$base" Rscript timing.R save "$work/baseline.rds"
for build in base new; do
    for w in 1 4; do
        OMP_NUM_THREADS=$w R_LIBS="${!build}" taskset -c "${CPUS:-12-15}" Rscript phases.R > "phases-$build-$w.csv"
    done
done
for w in 1 4; do
    OMP_NUM_THREADS=$w R_LIBS="$new" taskset -c "${CPUS:-12-15}" Rscript timing.R compare "$work/baseline.rds" > "timing-$w.csv"
    OMP_NUM_THREADS=$w R_LIBS="$new" taskset -c "${CPUS:-12-15}" Rscript timing.R check "$work/baseline.rds" > "check-$w.csv"
done
for build in base new; do
    R_LIBS="${!build}" Rscript allocation.R > "allocation-$build.csv"
done
