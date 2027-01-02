set -euo pipefail
export OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 MALLOC_ARENA_MAX=2
here=$(dirname "$0")
for t in 1 4; do
 cpus=1,2,3,6
 if [[ $t == 1 ]]; then cpus=2; fi
 export OMP_NUM_THREADS=$t XTX_THREADS=$t
 for lang in py R; do
    cmd=(python/.venv/bin/python)
    if [[ $lang == R ]]; then cmd=(Rscript --vanilla); fi
    for b in "$1" "$2" "$2" "$1"; do
        export XTX_EXPECT=$PWD/.arch/study/$b
        export PYTHONPATH=$XTX_EXPECT/src/python/src R_LIBS=$XTX_EXPECT/lib
        taskset -c "$cpus" "${cmd[@]}" "$here/ops.$lang" | awk -v l=$lang -v t=$t -v b=$b '{print l,t,b,$0}'
    done
 done
done
