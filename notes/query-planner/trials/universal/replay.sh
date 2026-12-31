#!/usr/bin/env bash
# Run from the repository root.
set -euo pipefail
here="$PWD/notes/query-planner/trials/universal"
export PATH="$PWD/python/.venv/bin:$PATH"
build=$(mktemp -d)
echo "Temporary builds and results in $build"
git archive c882c760 python | tar -x -C "$build"
cd "$build"
mv python base
cp -R base trial
patch -s -p1 -d trial < "$here/regions.patch"
meson setup baseobj base --buildtype=release
meson compile -C baseobj -j4
cp baseobj/_core*.so base/src/XtX/
meson setup uni trial --buildtype=release
meson compile -C uni -j4
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
runner=()
if [ -n "${CPUS:-}" ]; then runner=(taskset -c "$CPUS"); fi
for output in first second; do
    "${runner[@]}" python "$here/gram.py" > "$output.csv"
done
