#!/usr/bin/env bash
# Run at repository root. All compiles and timing files stay in a new directory.
set -eu
p=$PWD/notes/optimization-audit/work/weights
d=$(mktemp -d)
echo "Output in $d"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir "$d/lib" "$d/old"
cp -R r "$d/r"
cp c/include/*.h c/src/*.c "$d/r/src/core/"
R CMD INSTALL --preclean -l "$d/lib" "$d/r"
patch -R "$d/r/src/core/cells.c" < "$p/change.patch"
R CMD INSTALL --preclean -l "$d/old" "$d/r"
export R_LIBS="$d/lib"
old="$d/old/XtX/libs/XtX.so"
Rscript "$p/paired.R" "$old" >"$d/paired.csv"
patch "$p/paired.R" -o "$d/wide.R" < "$p/wide.patch"
Rscript "$d/wide.R" "$old" >"$d/wide.csv"
Rscript "$p/repeated.R" "$old" >"$d/repeated.csv"
mkdir "$d/forced"
sed 's/if (nf > 1 \&\& !D.crossed/if (0 \&\& nf > 1 \&\& !D.crossed/' c/src/cells.c > "$d/r/src/core/cells.c"
R CMD INSTALL --preclean -l "$d/forced" "$d/r"
Rscript "$p/four.R" "$d/forced/XtX/libs/XtX.so" >"$d/four.csv"
