#!/bin/sh
# Run from this directory. Supply a scratch folder and an LP64 OpenBLAS shared object.
set -eu
d=${1:?scratch folder}
blas=${2:?OpenBLAS shared library}
mkdir -p "$d"
c=../../../../c
gcc -O2 -ffp-contract=off -fopenmp -ffunction-sections -fdata-sections -I"$c/include" \
    study.c "$c/src/rows.c" "$c/src/groups.c" "$c/src/structured.c" "$c/src/contract.c" \
    -Wl,--gc-sections "$blas" -lm -o "$d/study"
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_DYNAMIC=FALSE "$d/study" > "$d/results.csv"
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_DYNAMIC=FALSE "$d/study" > "$d/repeat.csv"
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_DYNAMIC=FALSE "$d/study" wide > "$d/wide.csv"
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_DYNAMIC=FALSE "$d/study" nine > "$d/nine.csv"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$d/study" cancel > "$d/cancellation.csv"
