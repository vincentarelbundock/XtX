set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export PURELIB=$(python -c 'import sysconfig;print(sysconfig.get_path("purelib"))')
taskset -c "${CPUS:-4-7}" python -S allocation_probe.py
