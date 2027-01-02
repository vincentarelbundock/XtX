#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"/..
test ! -e checkedQuad
mkdir checkedQuad
cp -a after/{Makefile,c,python,r,tools} checkedQuad/
python3 - <<'PYTHON'
from pathlib import Path
s = Path('final/c/src/rows.c').read_text()
start = s.index('    if (sparse) {',s.index('static void quadratic('))
end = s.index('    if (block > n)',start)
Path('checkedQuad/c/src/rows.c').write_text(s[:start].replace(
    'int block = dense ? xtx_block_rows(width,XTX_BLAS_PANEL) : 1;',
    'int block = dense ? xtx_block_rows(width,XTX_BLAS_PANEL) : sparse ? BLOCK : 1;') + s[end:])
PYTHON
taskset -c 2 bash review/build.sh checkedQuad
