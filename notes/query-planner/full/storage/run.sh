#!/usr/bin/env bash
set -euo pipefail
src="${1:-/tmp/xtx-gram-base}"
export PATH="$PWD/python/.venv/bin:$PATH"
work=$(mktemp -d /tmp/xtx-storage.XXXXXX)
echo "$work"
cp -a "$src" "$work/base"
cp -a "$src" "$work/test"
cp notes/query-planner/full/storage/{*.patch,instrument.py,bench.py,report.py,measure.sh} "$work"
cd "$work"
python instrument.py
for d in base test; do
    meson setup "obj-$d" "$d/python"
done
build() {
    cp "$1/c/src/structured.c" "$1/python/src/XtX/core/"
    meson compile -C "obj-$1" -j3
    cp "obj-$1"/_core*.so "$1/python/src/XtX/"
}
build base
(cd test && git apply --unidiff-zero ../layout.patch)
build test
bash measure.sh
cp test.csv first.csv
(cd test && git apply --unidiff-zero ../borrow.patch)
build test
sed 's/for d in base test/for d in test/' measure.sh | bash
python report.py
