#!/bin/sh
# Run from the repository root. Work only on a disposable copy.
set -eu
dir=$(mktemp -d)
mkdir "$dir/lib" "$dir/r"
cp -R r/R r/inst r/src r/NAMESPACE r/DESCRIPTION r/configure "$dir/r/"
cp c/src/*.c c/include/*.h "$dir/r/src/core/"
python3 - "$dir/r/src/core/structured.c" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
s = p.read_text()
i = s.index("void xtx_core_struct_gram(")
j = s.index("{", i) + 1
p.write_text(s[:i] + Path("notes/query-planner/full/rows.c").read_text() + "\n" + s[i:j] + """
    const char *mode = getenv("XTX_FACTOR_GROUP_TRIAL");
    if (mode && *mode == '1' && factor_gram(S, w, nthreads, Gout)) return;""" + s[j:])
PY
MAKEFLAGS=-j4 R CMD INSTALL --preclean --no-docs -l "$dir/lib" "$dir/r" >"$dir/log" 2>&1 || { tail -20 "$dir/log" >&2; exit 1; }
R_LIBS="$dir/lib" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE Rscript notes/query-planner/full/rows.R
