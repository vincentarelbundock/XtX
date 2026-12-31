#!/bin/sh
# From repository root. Change the planner in a disposable build only.
set -eu
dest=${1:?supply a fresh absolute path}
mkdir -p "$dest/lib"
cp -R r "$dest/"
cp c/src/*.c c/include/*.h "$dest/r/src/core/"
sed -i '/int \*map = limit >= 1/i\        const char *force = getenv("STUDY_ROUTE");\n        if (force && !strcmp(force, "Cells")) limit = n - 1;\n        if (force && !strcmp(force, "Pairs")) limit = 0;' "$dest/r/src/core/cells.c"
MAKEFLAGS=-j2 R CMD INSTALL --preclean --no-byte-compile --no-docs --no-help -l "$dest/lib" "$dest/r"
