set -e
if [[ -n ${XTX_ENV:-} ]]; then source "$XTX_ENV"; fi
export OMP_NUM_THREADS=1
for v in "$@"; do
PYTHONPATH=$PWD/$v/python/src:$PYTHONPATH taskset -c 0 python -S review/workloads.py $v ${ROUND:-1}
done
