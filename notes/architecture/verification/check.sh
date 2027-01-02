#!/usr/bin/env bash
# Check the same isolated build used for comparisons. From the repository root.
ulimit -c 0
set -euo pipefail
export PATH="$PWD/python/.venv/bin:$PATH"
arm=candidate
home=$PWD/.arch/study/$arm
dest=$PWD/.arch/study/closeout/checks
src=notes/architecture/verification
workers=${XTX_TEST_WORKERS:-3}
[[ $workers =~ ^[1-9][0-9]*$ ]] || exit 2
rev=$(cat "$home/rev")
mkdir "$dest"
git archive "$rev" README.md website/python.typ | tar -x -C "$home/src"
export XTX_EXPECT="$home" R_LIBS="$home/lib" PYTHONPATH="$home/src/python/src:$dest"
export OMP_NUM_THREADS=4 OMP_THREAD_LIMIT=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export POLARS_MAX_THREADS=2 OPENBLAS_DEFAULT_NUM_THREADS=1 BLIS_NUM_THREADS=1
export R_PROFILE_USER="$dest/Rprofile"
echo 'options(xtx.threads = 1L)' > "$R_PROFILE_USER"
printf '%s\n' 'import os, XtX' 'XtX.options(threads=2)' \
    'assert XtX._core.__file__.startswith(os.environ["XTX_EXPECT"] + "/")' > "$dest/xtx_test_threads.py"
Rscript -e 'stopifnot(startsWith(find.package("XtX"), Sys.getenv("XTX_EXPECT")))'
echo "Full R tests"
XTX_TESTS=full R_NOT_CRAN=true Rscript tools/test-r.R "$workers" 2>&1 | tee "$dest/R.log"
echo "Full Python tests"
XTX_TESTS=full python -m pytest -n "$workers" -p xtx_test_threads --tb=short -q -rs \
    "$home/src/python/tests" 2>&1 | tee "$dest/python.log"
echo "R package check"
git archive "$rev" r | tar -x -C "$dest"
(
    cd "$dest"
    unset XTX_TESTS R_NOT_CRAN NOT_CRAN
    export _R_CHECK_CRAN_INCOMING_=false _R_CHECK_FORCE_SUGGESTS_=false
    R CMD build r
    R CMD check --no-manual XtX_*.tar.gz
) 2>&1 | tee "$dest/package.log"
echo "Independent numerical references"
for t in 1 4; do
    for test in oracle quadratics fit; do
        XTX_THREADS=$t OMP_NUM_THREADS=$t OMP_THREAD_LIMIT=$t \
            python "$src/$test.py" > "$dest/$test-$t.tsv"
    done
done
echo "Correctness checks completed. Logs are in $dest."
