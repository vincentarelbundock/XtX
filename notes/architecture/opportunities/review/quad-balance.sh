#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"/..
test ! -e balancedQuad
cp -a checkedQuad balancedQuad
python3 - <<'PY'
from pathlib import Path
f = Path("balancedQuad/c/src/rows.c")
s = f.read_text()
a = "    if (block > n) block = (int)n;\n    xtx_len blocks = xtx_block_count(n,block);"
assert s.count(a) == 1
f.write_text(s.replace(a, """    if (sparse) {
        xtx_len span = xtx_block_count(n,xtx_worker_count(threads,n));
        if (block > span) block = (int)span;
    }
""" + a))
PY
taskset -c 2 bash review/build.sh balancedQuad
if [[ -n ${XTX_ENV:-} ]]; then source "$XTX_ENV"; fi
python -BS review/quadratic.py balancedQuad
cat review/quad-balancedQuad.tsv
