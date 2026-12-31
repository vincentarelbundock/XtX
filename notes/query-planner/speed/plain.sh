#!/usr/bin/env bash
# Run from repository root after building both hosts and the two helper libraries.
set -eu
root=$(realpath "$1")
build=$2
dest=$root/$build/metrics
mkdir -p "$dest"
p=notes/query-planner/plain-probe
py=python/.venv/bin/python
export PYTHONPATH="$root/$build/python/src:$($py -c 'import sysconfig;print(sysconfig.get_path("purelib"))')"
export R_LIBS="$root/$build/lib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
sed 's/\["eager","input","wrapped","trial"\]/["eager","input","wrapped"]/; s/if n==3000 else/if n>0 else/' "$p/probe.py" > "$dest/issue.py"
sed 's/mode %in% c("eager","plain")/mode == "eager"/' "$p/probe.R" > "$dest/issue.R"
taskset -c 8-11 "$py" -S "$dest/issue.py" "$root/rss.so" > "$dest/python.csv"
echo 'n,p,threads,mode,time_ms,plan_us,rise_MiB,steps' > "$dest/r.csv"
for mode in eager plain wrapped; do
    taskset -c 8-11 Rscript "$dest/issue.R" "$mode" "$root/rss.so" >> "$dest/r.csv"
done
for w in 1 4; do
    export OMP_NUM_THREADS=$w
    sed "s/threads=1/threads=$w/g;s/(384,384))/(384,384),(16384,128),(1024,1024))/" "$p/full.py" > "$dest/full.py"
    sed "s/c(384,384)))/c(384,384),c(16384,128),c(1024,1024)))/;s/xtx.threads=1/xtx.threads=$w/;s/crossprod(d)/crossprod(a)/g;s/wrapped=function() crossprod(a)/wrapped=function() crossprod(d)/;s/wrapped_block=function() design_fuse({crossprod(a)})/wrapped_block=function() design_fuse({crossprod(d)})/" "$p/full.R" > "$dest/full.R"
    if [ "$build" = base ]; then
        # Plain crossprod is eager on this build, so there is no plan or capture phase.
        sed -i 's/metric <- design_fuse.*/metric <- NA_real_/;s/capture=capture,/capture=function() NULL,/;s/median(samples\[j,\])/if (j==1) NA_real_ else median(samples[j,])/' "$dest/full.R"
    fi
    taskset -c 8-11 "$py" -S "$dest/full.py" > "$dest/full-python-$w.csv"
    taskset -c 8-11 Rscript "$dest/full.R" "$root/full.so" > "$dest/full-r-$w.csv"
done
