#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"/..
if [[ -n ${XTX_ENV:-} ]]; then source "$XTX_ENV"; fi
mkdir -p noSIMD
cp -R after/python after/c noSIMD/
python -S - <<'PY'
from pathlib import Path
rp=Path('c/src/reduce.c')
old=(Path('before')/rp).read_text()
s=(Path('after')/rp).read_text()
def restore(lo,hi,src=None):
    global s
    s=s[:s.index(lo)]+old[old.index(src or lo):old.index(hi)]+s[s.index(hi):]
restore('/* Runtime FMA','/* Keep high sums','/* Accelerate the explicit')
restore('XTX_FMA_KERNEL(xtx_dot_block','    xtx_dot_operands(&a,&b,&c);','XTX_FMA_DISPATCH\nstatic void xtx_dot_block')
restore('XTX_FMA_KERNEL(project_rows','    int terms = x->columns','static void project_rows')
restore('/* Independent columns share','static void accumulate_rows','/* A grouped transpose owns')
restore('    double *out;\n    int width;\n} column_task;', '/* Independent columns need','    double *out;\n} column_task;')
restore('    /* Batch whole independent columns','    /* Include initialization and finalization','    column_task job =')
s=s.replace('group_column(cells,p->by,at,m,col,ones ? NULL : w,1);','group_column(cells,p->by,at,m,col,ones ? NULL : w);')
s=s.replace('XTX_FMA_KERNEL(column_product, (','XTX_FMA_DISPATCH\nstatic void column_product(').replace('int diagonal),\n               (x,y,w,sums,first,m,slots,by,stride,diagonal))','int diagonal)')
assert 'XTX_FMA_KERNEL' not in s
for name in (rp,'python/src/XtX/core/reduce.c'):
    (Path('noSIMD')/name).write_text(s)
PY
diff -u after/c/src/reduce.c noSIMD/c/src/reduce.c > review/simd.diff || test "$?" = 1
CC=gcc meson setup build-noSIMD noSIMD/python
ninja -C build-noSIMD -j 2
cp build-noSIMD/_core*.so noSIMD/python/src/XtX/
