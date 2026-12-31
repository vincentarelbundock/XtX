#!/usr/bin/env bash
# Build a separate Python extension with the same core, including both changed C paths.
ulimit -c 0
set -euo pipefail
arm=$1
d=$PWD/.arch/study
root=$d/sanitize-$arm
[[ $arm =~ ^[a-zA-Z0-9_-]+$ ]] && test ! -e "$root" || exit 2
export PATH="$PWD/python/.venv/bin:$PATH" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mkdir "$root"
git archive "$(cat "$d/$arm/rev")" python | tar -x -C "$root"
meson setup --buildtype=debugoptimized -Dopenmp=enabled -Db_sanitize=address,undefined \
    -Db_lundef=false "$root/build" "$root/python"
ninja -C "$root/build" -j2
cp "$root"/build/_core*.so "$root/python/src/XtX/"
cp "$d/$arm/src/python/src/sitecustomize.py" "$root/python/src/"
export PYTHONPATH="$root/python/src" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
export LD_PRELOAD="$(cc -print-file-name=libasan.so)"
exec python -c '
import os, pytest, XtX
assert XtX._core.__file__.startswith(os.environ["PYTHONPATH"]+"/")
XtX.options(threads=4)
raise SystemExit(pytest.main(["-q", "python/tests/test_group_kernels.py", "python/tests/test_groups.py",
                             "python/tests/test_prepared.py", "-k", "not remote and not duckdb"]))
'
