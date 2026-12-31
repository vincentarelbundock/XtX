#!/bin/sh
# Run from repository root with a fresh scratch directory.
set -eu
d=$(realpath "${1:?scratch directory}")
mkdir "$d/lib"
cp -R r "$d/"
cp c/src/*.c c/include/*.h "$d/r/src/core/"
python3 - "$d/r/src/core/cells.c" <<'PY'
import sys
from pathlib import Path
p=Path(sys.argv[1])
s=p.read_text()
line='double work = m > 0 ? m * cell - n : rows;'
assert s.count(line)==1
s=s.replace(line,'''const char *policy = getenv("STUDY_CHARGE");
        double pairs = nf * (nf - 1.) / 2;
        double passes = !policy ? 1 : !strcmp(policy,"none") ? 0 :
            !strcmp(policy,"maps") ? pairs : !strcmp(policy,"sums") ? pairs + nf : 1;
        double work = m > 0 ? m * cell - n * passes : rows;''')
p.write_text(s)
PY
MAKEFLAGS=-j2 R CMD INSTALL --preclean --no-byte-compile --no-docs --no-help -l "$d/lib" "$d/r" >"$d/build.log" 2>&1 || { tail -10 "$d/build.log"; exit 1; }
