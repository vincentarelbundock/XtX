#!/usr/bin/env bash
set -eu
d=$(realpath "${1:?supply empty scratch directory}")
src=notes/query-planner/scheduling
export PATH="$PWD/python/.venv/bin:$PATH"
git archive 59d5eb00 c r python | tar -x -C "$d"
python "$src"/diagnostic.py "$d"
cc -shared -O2 -fPIC -pthread notes/query-planner/guard/rss.c -o "$d/rss.so"
mkdir "$d/lib"
MAKEFLAGS=-j4 R CMD INSTALL --preclean -l "$d/lib" "$d/r" > "$d/build.log" 2>&1
meson setup "$d/obj" "$d/python" --buildtype=release
meson compile -C "$d/obj" -j4
cp "$d"/obj/_core*.so "$d/python/src/XtX/"
