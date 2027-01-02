#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"/..
if [[ -n ${XTX_ENV:-} ]]; then source "$XTX_ENV"; fi
for name in retryAll generalDiag; do
    mkdir -p "$name"
    cp -R after/python after/c "$name/"
    python -S - "$name" <<'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1])
file = root/'c/src/reduce.c'
text = file.read_text()
if root.name == 'retryAll':
    before, after = 'if (status == XTX_ROW_DECLINED) return first;', 'if (status == XTX_ROW_DECLINED) return 0;'
else:
    before = 'if (!p.use.design[j]) continue;\n        const sctx *s = d[j].score_parent'
    after = before.replace('if (!p.use', 'if (diagonal || !p.use')
assert text.count(before) == 1
text = text.replace(before, after)
file.write_text(text)
(root/'python/src/XtX/core/reduce.c').write_text(text)
PY
    diff -u after/c/src/reduce.c "$name/c/src/reduce.c" > "review/$name.diff" || test "$?" = 1
    CC=gcc taskset -c 7 meson setup "build-$name" "$name/python"
    taskset -c 7 ninja -C "build-$name" -j 1
    cp "build-$name"/_core*.so "$name/python/src/XtX/"
done
