#!/bin/sh
# Run from notes/query-planner with an empty scratch directory.
set -eu
d=${1:?empty scratch directory}
mkdir -p "$d/lib"
test ! -e "$d/r"
cp -R ../../r "$d/r"
cp ../../c/src/*.c ../../c/include/*.h "$d/r/src/core/"
cat executor.c >> "$d/r/src/core/rows.c"
sed -i '/    counts <- context$counts/r hook.R' "$d/r/R/graph.R"
sed -i '/^SEXP xtx_graph_tiles/i SEXP study_query(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);' "$d/r/src/init.c"
sed -i '/{"xtx_graph_tiles"/i\    {"study_query", (DL_FUNC) \&study_query, 7},' "$d/r/src/init.c"
MAKEFLAGS=-j6 R CMD INSTALL --preclean --no-byte-compile --no-docs --no-help -l "$d/lib" "$d/r"
