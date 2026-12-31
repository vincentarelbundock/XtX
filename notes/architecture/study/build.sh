#!/usr/bin/env bash
# Run at the repository root. A fresh output directory is required.
ulimit -c 0
set -euo pipefail
rev=$(git rev-parse --verify "${1:?revision}^{commit}")
root="$PWD/.arch/study/${2:?build name}"
[[ $2 =~ ^[a-zA-Z0-9_-]+$ ]] && test ! -e "$root" || exit 2
mkdir -p "$root"/{src,lib}
git archive "$rev" r python c Makefile | tar -x -C "$root/src"
git diff --binary "$rev" HEAD -- c r python > "$root/changes.patch"
echo "$rev" > "$root/rev"
export PATH="$PWD/python/.venv/bin:$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "$root/src"
make sync-check
find c r python -type f -print0 | sort -z | xargs -0 sha256sum > "$root/sources.sha256"
R CMD INSTALL -l "$root/lib" r > "$root/install" 2>&1
meson setup --buildtype=release -Dopenmp=enabled "$root/build" python > "$root/build.log"
ninja -C "$root/build" -j2 >> "$root/build.log"
cp "$root"/build/_core*.so python/src/XtX/
# Hide editable-install import hooks, which would otherwise load the checkout.
printf '%s\n' 'import sys' "sys.meta_path[:] = [f for f in sys.meta_path if type(f).__module__ != '_xtx_editable_loader']" > python/src/sitecustomize.py
export R_LIBS="$root/lib" PYTHONPATH="$root/src/python/src" XTX_EXPECT="$root"
Rscript -e 'options(xtx.threads=1L); library(XtX); stopifnot(startsWith(find.package("XtX"), Sys.getenv("XTX_EXPECT"))); cat(find.package("XtX"), sessionInfo()$BLAS, "\n")'
python -c 'import os, XtX; XtX.options(threads=1); print(XtX._core.__file__); assert XtX._core.__file__.startswith(os.environ["XTX_EXPECT"])'
sha256sum "$root"/lib/XtX/libs/XtX.so "$root"/src/python/src/XtX/_core*.so
