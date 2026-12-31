#!/usr/bin/env bash
# Scratch library built using build.sh. CPU lists below match the study machine.
set -eu
cd "$(dirname "$0")"
export R_LIBS="${1:?supply absolute scratch directory}/lib"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 OMP_DYNAMIC=FALSE
unset OMP_NUM_THREADS
case "$2" in
    four) cpus=0,1,6,7; mode=threads ;;
    full) cpus=0-15; mode=threads ;;
    floor) cpus=0-7; mode=floor ;;
    eight) cpus=0-7; mode=threads ;;
    *) exit 1 ;;
esac
taskset -c "$cpus" Rscript profile.R "$mode" >"$2.csv"
