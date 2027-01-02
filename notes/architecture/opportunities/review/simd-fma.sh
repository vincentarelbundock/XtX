#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"/..
if [[ -n ${XTX_ENV:-} ]]; then source "$XTX_ENV"; fi
mkdir -p fmaOnly
cp -R after/python after/c fmaOnly/
python -S - <<'PY'
from pathlib import Path
rp=Path('c/src/reduce.c')
old=(Path('noSIMD')/rp).read_text()
s=(Path('after')/rp).read_text()
s=s[:s.index('/* Independent columns share')]+old[old.index('/* A grouped transpose owns'):]
s=s.replace('XTX_FMA_DISPATCH\nstatic void group_column(', 'XTX_FMA_KERNEL(group_column, (').replace('const double *x, const double *w)\n{\n    for (int i = 0; i < m; i++) add_cell','const double *x, const double *w), (cells,by,at,m,x,w))\n{\n    for (int i = 0; i < m; i++) add_cell')
for name in (rp,'python/src/XtX/core/reduce.c'):
    (Path('fmaOnly')/name).write_text(s)
PY
diff -u after/c/src/reduce.c fmaOnly/c/src/reduce.c > review/simd-fma.diff || test "$?" = 1
CC=gcc meson setup build-fmaOnly fmaOnly/python
ninja -C build-fmaOnly -j 2
cp build-fmaOnly/_core*.so fmaOnly/python/src/XtX/
for pair in "fmaOnly noSIMD fma" "after fmaOnly group"; do
    set -- $pair
    sed -e "s/after/$1/g; s/noSIMD/$2/g; s/simd-raw/simd-$3-raw/g; s/simd-report/simd-$3-report/g; s/simd.tsv/simd-$3.tsv/g" review/simd-run.sh > review/simd-$3-run.sh
    sed -e "s/after/$1/g; s/noSIMD/$2/g; s/simd-raw/simd-$3-raw/g" review/simd-report.py > review/simd-$3-report.py
    bash review/simd-$3-run.sh
done
