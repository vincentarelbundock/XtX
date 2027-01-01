#!/usr/bin/env bash
# Test an isolated copy of the selected revision and its own C core.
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
from pathlib import Path
import os, pytest, XtX
src = Path(os.environ["PYTHONPATH"])
assert Path(XtX._core.__file__).is_relative_to(src)
XtX.options(threads=4)
tests = src.parent / "tests"
cases = {
    "group*", "prepared", "binding_lifetime", "blocks", "block_positions",
    "partition_orders", "ordered_scales", "signed_contrasts", "shift_blocks",
    "selected_*", "score_workspace", "quad_selection_accuracy", "operator_grid",
    "stat_panels", "statistics_storage", "mixed_support",
}
paths = sorted({str(path) for name in cases for path in tests.glob("test_" + name + ".py")})
raise SystemExit(pytest.main(["-q", "-k", "not remote and not duckdb", *paths]))
'
