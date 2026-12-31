set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
lib=$(python -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
for d in base test; do
    PYTHONPATH="$PWD/$d/python/src:$lib" taskset -c 4-7 python -S bench.py "$d" > "$d.csv"
done
