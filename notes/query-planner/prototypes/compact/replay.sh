#!/usr/bin/env bash
# Run from the repository root with the XtX Python environment installed.
set -euo pipefail
here="$PWD/notes/query-planner/prototypes/compact"
export PATH="$PWD/python/.venv/bin:$PATH"
build=$(mktemp -d)
echo "Building and writing results in $build"
git archive c882c760 c python r | tar -x -C "$build"
cd "$build"
cp -R python base
cp -R r r0
patch -s -p1 < "$here/compact.patch"
for dest in python/src/XtX/core r/src/core; do
    cp c/src/{structured,contract}.c c/include/xtx_core.h "$dest/"
done
meson setup baseobj base --buildtype=release
meson compile -C baseobj -j4
cp baseobj/_core*.so base/src/XtX/
meson setup obj python --buildtype=release
meson compile -C obj -j4
mkdir lib0 lib1
for b in 0 1; do
    src=r
    if [ "$b" = 0 ]; then src=r0; fi
    MAKEFLAGS=-j4 R CMD INSTALL --no-docs --no-help --no-byte-compile -l "lib$b" "$src"
done
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
runner=()
if [ -n "${CPUS:-}" ]; then runner=(taskset -c "$CPUS"); fi
"${runner[@]}" python "$here/measure.py" > python.csv
for b in 0 1; do
    "${runner[@]}" Rscript "$here/check.R" "lib$b" > "r$b.csv"
done
