#!/usr/bin/env bash
# Use the package mirrors under .arch/study. See diagnostics.md for a fresh copy.
ulimit -c 0
set -euo pipefail
s=notes/architecture/study
d=$PWD/.arch/study
arm=${1:-base}
trace="diag-$arm"
[[ $arm =~ ^[a-zA-Z0-9_-]+$ ]] && test ! -e "$d/$trace" || exit 2
mkdir -p "$d/$trace/lib"
cp -R "$d/$arm/src/r" "$d/$trace/r"
python3 "$s/diagnostics.py" "$d/$trace/r/src/core" "$(cat "$d/$arm/rev")"
R CMD INSTALL --preclean -l "$d/$trace/lib" "$d/$trace/r" >"$d/$trace/install" 2>&1
for t in 1 4; do
    for b in "$arm" "$trace"; do
        OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=$t R_LIBS="$d/$b/lib" taskset -c 0,2,4,6 \
            Rscript --vanilla "$s/routes.R" "$t" "$d/$b-$t.rds" >"$d/$b-$t.out" 2>"$d/$b-$t.err"
    done
    cmp "$d/$arm-$t.rds" "$d/$trace-$t.rds"
    cmp "$d/$arm-$t.out" "$d/$trace-$t.out"
    grep '^XTX_DIAG' "$d/$trace-$t.err" > "$d/$trace-$t.log"
done
