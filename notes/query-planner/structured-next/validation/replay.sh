#!/usr/bin/env bash
# Run from the root of the XtX checkout on Linux.
set -euo pipefail
notes="$PWD/notes/query-planner/structured-next"
export PATH="$PWD/python/.venv/bin:$PATH"
d=$(mktemp -d)
echo "Building and saving results in $d"
git archive 59d5eb00 c r python | tar -xf - -C "$d"
cp "$notes/validation/"{*.py,*.R} "$d/"
cd "$d"
patch -s -p1 < "$notes/harness.patch"
patch -s -p1 < "$notes/validation/overlap.patch"
mkdir lib libp
build() {
    for dest in r/src/core python/src/XtX/core; do
        cp c/src/{structured,contract,rows}.c c/include/xtx_core.h "$dest/"
        if [[ -f c/include/probe.h ]]; then cp c/include/probe.h "$dest/"; fi
    done
    if [[ ! -d obj ]]; then meson setup obj python --buildtype=release; fi
    meson compile -C obj -j4
    cp obj/_core*.so python/src/XtX/
    MAKEFLAGS=-j4 R CMD INSTALL --no-docs --no-help --no-byte-compile -l "$1" r
}
build lib
lib=$(python -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
export R_LIBS="$d/lib" PYTHONPATH="$d/python/src:$d/python/tests:$lib"
unset TEST_OBSERVED PROFILE_CASE
runner=()
if [[ -n ${CPUS:-} ]]; then runner=(taskset -c "$CPUS"); fi
for script in q rect; do
    "${runner[@]}" Rscript "$script.R" > "$script-r.csv"
    "${runner[@]}" python -S "$script.py" > "$script-python.csv"
done
"${runner[@]}" python -S "$notes/bench.py" 4096 65536 >random.csv
"${runner[@]}" python -S "$notes/bench.py" broad 16384 >broad.csv
sed 's/c("mixed","interaction","factor","dense")/c("dense")/' rect.R >dense.R
sed 's/\[(65536,128),(400000,512)\]+.*/[(2048,2048),(8192,1024)]:/;s/("independent","repeat","cross","slope","mixed","nine","factor")/("slope","mixed","nine")/' q.py >short.py
sed 's/for(z in list(.*/for(z in list(c(2048,2048),c(8192,1024))){/;s/c("independent","repeat","cross","slope","mixed","nine","factor")/c("slope","mixed","nine")/' q.R >short.R
export OMP_NUM_THREADS=1
"${runner[@]}" Rscript dense.R >dense-repeat-r.csv
"${runner[@]}" Rscript repeated.R >repeated-r.csv
"${runner[@]}" Rscript short.R >short-r.csv
python -S instrument.py
build libp
"${runner[@]}" python -S short.py >short-python.csv
"${runner[@]}" Rscript extra.R >extra-r.csv
"${runner[@]}" python -S extra.py >extra-python.csv
"${runner[@]}" python -S controls.py
"${runner[@]}" Rscript controls.R
export R_LIBS="$d/libp" OMP_NUM_THREADS=4
"${runner[@]}" Rscript probe.R 2>probe-r.csv
"${runner[@]}" python -S probe.py 2>probe-python.csv
