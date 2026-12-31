# From repository root, pass a new absolute temporary directory.
set -eu
d=$1
dir=notes/query-planner
export PATH="$PWD/python/.venv/bin:$PATH"
mkdir -p "$d/base" "$d/combined/python"
git archive bcdb4323 python/src python/meson.build python/meson.options | tar x -C "$d/base"
cp -r python/src python/meson.build python/meson.options "$d/combined/python/"
cc -fPIC -shared -pthread -O2 "$dir/guard/rss.c" -o "$d/rss.so"
for b in base combined; do
    meson setup "$d/$b/obj" "$d/$b/python" --buildtype=release >"$d/$b/meson.log"
    meson compile -C "$d/$b/obj" -j4 >>"$d/$b/meson.log"
    cp "$d/$b"/obj/_core*.so "$d/$b/python/src/XtX/"
done
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
for t in 1 4; do
    export OMP_NUM_THREADS=$t
    for r in 1 2; do
        pair="base combined"
        if [ "$r" = 2 ]; then pair="combined base"; fi
        for b in $pair; do
            echo "$(date +%T) $b $t $r"
            taskset -c 4-7 python "$dir/audit-python.py" "$d" "$b" "$t" "$d/py-$t-$r-$b.csv"
        done
    done
done
python "$dir/audit-python-summary.py" "$d"
