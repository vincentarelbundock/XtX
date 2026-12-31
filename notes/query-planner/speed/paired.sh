#!/usr/bin/env bash
# Interleave complete cases in two long-lived processes on the same CPUs.
set -eu
root=$(realpath "$1")
host=$2
round=$3
dir=notes/query-planner/guard
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export TOKEN=$(mktemp -d)
if [ "$host" = py ]; then
    sed '/^import XtX as xt/a from XtX._diagonals import gram_diagonal\nfrom XtX._design import quadratic_diagonal
         s/xt\.gram_diagonal/gram_diagonal/g;s/xt\.quadratic_diagonal/quadratic_diagonal/g
         /out.writerow(.*py.*build.*threads.*n,p,key/i\                token=Path(os.environ["TOKEN"])/build\n                while not token.exists(): time.sleep(.001)
         /out.writerow(.*py.*build.*threads.*n,p,key/a\                token.rename(token.with_name("new" if build=="base" else "base"))
         ' "$dir/workloads.py" > "$TOKEN/a.py"
else
    sed '1a gram_diagonal <- XtX:::gram_diagonal\nquadratic_diagonal <- XtX:::quadratic_diagonal
         /row <- data.frame(host=/i\            token <- file.path(Sys.getenv("TOKEN"),build)\n            while(!file.exists(token)) Sys.sleep(.001)
         /first <- FALSE/a\            file.rename(token, file.path(Sys.getenv("TOKEN"), if(build=="base") "new" else "base"))
         ' "$dir/workloads.R" > "$TOKEN/a.R"
fi
for t in 1 4; do
    export OMP_NUM_THREADS=$t
    if ((round%2)); then touch "$TOKEN/base"; else touch "$TOKEN/new"; fi
    for build in base new; do
        out="$root/paired-$host-$t-$round-$build.csv"
        if [ "$host" = py ]; then
            timeout 300 taskset -c 4-7 python/.venv/bin/python "$TOKEN/a.py" "$root" "$build" "$t" "$out" &
        else
            R_LIBS="$root/$build/lib" timeout 300 taskset -c 0-3 Rscript "$TOKEN/a.R" "$root" "$build" "$t" "$out" &
        fi
        if [ "$build" = base ]; then pid=$!; else other=$!; fi
    done
    wait "$pid"
    wait "$other"
done
