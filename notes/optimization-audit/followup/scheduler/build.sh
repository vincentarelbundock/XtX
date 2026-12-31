#!/usr/bin/env bash
# Run at repository root with a fresh scratch directory.
set -eu
d=$(realpath "$1")
mkdir "$d/lib"
cp -r r "$d/"
cp c/src/*.c c/include/*.h "$d/r/src/core/"
cd "$d/r/src"
python3 - <<'PY'
from pathlib import Path
def swap(name,old,new):
    p=Path(name)
    s=p.read_text()
    assert s.count(old)==1, old
    p.write_text(s.replace(old,new))
swap("init.c","SEXP xtx_min_chunk_rows(", "int variant, last_choice;\nSEXP xtx_min_chunk_rows(")
swap("init.c","    xtx_len old = xtx_red_min_rows;", """    xtx_len old = xtx_red_min_rows;
    if (rows != R_NilValue && asReal(rows) < 0) {
        if (asReal(rows) < -1) variant = -(int)asReal(rows)-2;
        int t = last_choice; last_choice = 0; return ScalarInteger(t);
    }""")
h='core/xtx_core.h'
swap(h,'static inline int xtx_reduce_threads(', 'extern int variant, last_choice;\nstatic inline int xtx_reduce_threads(')
swap(h,'share >= XTX_RED_MIN_ROWS &&','((variant & 1) || share >= XTX_RED_MIN_ROWS) &&')
swap(h,'    return T;\n}\n\n/* First row of chunk','    last_choice = T; return T;\n}\n\n/* First row of chunk')
r='core/rows.c'
swap(r,'    int T = xtx_reduce_threads(nthreads_req, n, n * work, (double) len);','''    if ((variant & 2) && P.src)
        work = (variant & 4 ? 0. : JAC_ROW_COST) + (sym ? na * (na + 1.) : 2. * na * nb);
    else if ((variant & 4) && !(P.src && sym)) work -= (same ? 1 : 2) * JAC_ROW_COST;
    int T = xtx_reduce_threads(nthreads_req, n, n * work, (double) len);''')
for n in ['K','nrhs']:
    swap(r,'n * jac_scan_work(J) * '+n,'n * (jac_scan_work(J) - (variant & 4 ? JAC_ROW_COST : 0.)) * '+n)
swap(r,'n * jac_scan_work(J), p','n * (jac_scan_work(J) - (variant & 4 ? JAC_ROW_COST : 0.)), p')
PY
cd "$d"
MAKEFLAGS=-j2 R CMD INSTALL --preclean --no-byte-compile --no-docs --no-help -l "$d/lib" "$d/r" >build.log 2>&1 || { tail -15 build.log; exit 1; }
tail -2 build.log
