#!/bin/sh
# Pass two installed R libraries, a CPU mask and an output directory.
set -eu
old=${1:?original R library}
new=${2:?changed R library}
cores=${3:?CPU mask for taskset}
out=${4:?output folder}
mkdir -p "$out"
for t in 1 2; do
    for v in A1 B1 B2 A2; do
        case "$v" in A*) lib=$old ;; B*) lib=$new ;; esac
        OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="$t" R_LIBS="$lib" \
            taskset -c "$cores" Rscript "$(dirname "$0")/rectangular.R" "$out/$v-$t.rds" "$t" > "$out/$v-$t.txt"
    done
    cmp "$out/A1-$t.rds" "$out/B1-$t.rds"
    cmp "$out/A2-$t.rds" "$out/B2-$t.rds"
done
Rscript "$(dirname "$0")/summarize-rectangular.R" "$out"
for v in A B; do
    case "$v" in A) lib=$old ;; B) lib=$new ;; esac
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 R_LIBS="$lib" \
        taskset -c "$cores" Rscript "$(dirname "$0")/rectangular-stress.R" "$out/$v-stress.rds"
done
cmp "$out/A-stress.rds" "$out/B-stress.rds"
