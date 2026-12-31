#!/bin/sh
# From repository root, with one fresh scratch directory argument.
set -eu
d=$(realpath "$1")
mkdir "$d/lib"
cp -R r "$d/"
cp c/src/*.c c/include/*.h "$d/r/src/core/"
cd "$d/r/src/core"
python3 - <<'PY'
from pathlib import Path
def replace(file,old,new):
    p=Path(file)
    s=p.read_text()
    assert s.count(old)==1
    p.write_text(s.replace(old,new))
replace('rows.c','return G > 0 && n / G >= BLOCK;', '''const char *force = getenv("GROUPED_ROUTE");
    if (force && *force) return *force == 's' && G > 0;
    return G > 0 && n / G >= BLOCK;''')
# Recreate the earlier per-pair decision when starting from the updated core.
if 'entries[t >= na] += S.t[t].ns;' in Path('structured.c').read_text():
    replace('structured.c','    if (maps) cap = fmin(cap, (double) A->n * entries[0] * entries[1]);','')
    replace('structured.c','    double entries[2] = {0, 0};','')
    replace('structured.c','entries[t >= na] += S.t[t].ns;','')
    replace('structured.c','if (size > cap) return 0;','if (size > cap || (maps && cells > A->n)) return 0;')
replace('structured.c','if (size > cap || (maps && cells > A->n)) return 0;', '''if (size > cap) return 0;
            const char *force = getenv("GROUPED_ROUTE");
            if (force && *force ? *force == 'r' : maps && cells > A->n) return 0;''')
PY
cd "$d"
MAKEFLAGS=-j2 R CMD INSTALL --preclean --no-byte-compile --no-docs --no-help -l "$d/lib" "$d/r" >build.log 2>&1 || { tail -15 build.log; exit 1; }
tail -2 build.log
