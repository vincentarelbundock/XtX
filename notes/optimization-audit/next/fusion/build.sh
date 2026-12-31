#!/bin/sh
# From repository root, in an empty scratch directory.
set -eu
d=$(realpath "$1")
mkdir "$d/lib"
cp -R r "$d/"
cp c/src/*.c c/include/*.h "$d/r/src/core/"
python3 "$(dirname "$0")/patch.py" "$d/r"
MAKEFLAGS=-j2 R CMD INSTALL --preclean --no-byte-compile --no-docs --no-help -l "$d/lib" "$d/r" >"$d/build.log" 2>&1 || { tail -20 "$d/build.log"; exit 1; }
