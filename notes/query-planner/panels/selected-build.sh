#!/usr/bin/env bash
set -eu
root=$(realpath "${1:?empty scratch directory}")
export PATH="$PWD/python/.venv/bin:$PATH"
mkdir -p "$root/lib"
git archive 59d5eb00 c r python/src python/meson.build python/meson.options | tar -x -C "$root"
cc -shared -O2 -fPIC -pthread notes/query-planner/guard/rss.c -o "$root/rss.so"
python - "$root" <<'PY'
from pathlib import Path
import sys
root=Path(sys.argv[1])
s=(root/'c/src/rows.c').read_text()
s='#include <stdlib.h>\n#include <stdio.h>\n'+s
s=s.replace('if (P.src && !grp && !rows && n && cols <= XTX_BLAS_PANEL &&','''int mode = getenv("SELECT_MODE") ? atoi(getenv("SELECT_MODE")) : 0;
    int panel = mode == 0 ? cols <= XTX_BLAS_PANEL : mode == 1 ? cols <= INT_MAX : 0;
    if (P.src && !grp && !rows && n && panel &&''')
s=s.replace('    jac_reduce(n, T, len, o, selgram_rows', '''    if (getenv("SELECT_LOG")) fprintf(stderr,"%d,%d,%lld,%lld,%d,%d,%d,%lld\\n",
        mode,T,(long long)n,(long long)cols,na,nb,job.block,(long long)T*cols*job.block*8LL);
    jac_reduce(n, T, len, o, selgram_rows''')
for dest in ['r/src/core','python/src/XtX/core']:(root/dest/'rows.c').write_text(s)
PY
MAKEFLAGS=-j2 R CMD INSTALL --no-byte-compile --no-help -l "$root/lib" "$root/r" >"$root/R.log" 2>&1 & pid=$!
meson setup "$root/obj" "$root/python" --buildtype=release
meson compile -C "$root/obj" -j2
cp "$root"/obj/_core*.so "$root/python/src/XtX/"
wait "$pid"
