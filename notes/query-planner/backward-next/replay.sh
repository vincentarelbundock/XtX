#!/bin/sh
# Run from the repository root with the Python extension already built.
set -eu
d=notes/query-planner/backward-next
p=python/.venv/bin/python
work=$(mktemp -d)
echo "Replaying under $work" >&2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
lib=$("$p" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
ext=$("$p" -c 'import XtX._core; print(XtX._core.__file__)')
echo 'variant,k,extra,gemm,diagonal,trace' >"$work/cases.csv"
for m in candidate trial stack guard; do
    root="$work/$m/python/src"
    mkdir -p "$root"
    cp -R python/src/XtX "$root/"
    cp "$ext" "$root/XtX/"
    if [ "$m" != candidate ]; then
        patch -s -d "$work/$m" -p1 <"$d/$m.patch"
    fi
    export PYTHONPATH="$root:$lib"
    "$p" -S "$d/cases.py" "$m" >>"$work/cases.csv"
    "$p" -S "$d/bench.py" "$m" >"$work/$m.csv"
done
head -1 "$work/candidate.csv" >"$work/bench.csv"
for m in candidate trial stack guard; do
    tail -n+2 "$work/$m.csv" >>"$work/bench.csv"
done
