#!/usr/bin/env bash
set -eu
root=$(realpath "$1")
export PATH="$PWD/python/.venv/bin:$PATH"
mkdir -p "$root/lib"
git archive 59d5eb00 c r python/src python/meson.build python/meson.options | tar -x -C "$root"
python3 notes/query-planner/panels/instrument.py "$root"
for dest in "$root/r/src/core" "$root/python/src/XtX/core"; do
    cp "$root/c/src/"{tiles,structured}.c "$dest/"
done
MAKEFLAGS=-j4 R CMD INSTALL -l "$root/lib" "$root/r" >"$root/R.log" 2>&1 & pid=$!
meson setup "$root/obj" "$root/python" --buildtype=release
meson compile -C "$root/obj" -j4
cp "$root"/obj/_core*.so "$root/python/src/XtX/"
wait "$pid"
