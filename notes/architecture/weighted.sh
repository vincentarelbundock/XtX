#!/usr/bin/env bash
# Run once per installed build from the worktree root. Example:
#   bash notes/architecture/weighted.sh > .arch/weighted.tsv
#   PREPARED=0 THREADS=1 LANGUAGES=R bash notes/architecture/weighted.sh 128
ulimit -c 0
set -euo pipefail
ulimit -v 33554432
export MALLOC_ARENA_MAX=2 R_LIBS="${R_LIBS:-$PWD/.arch/lib}" REVISION="${REVISION:-$(git rev-parse --short=12 HEAD)}"
export REPS="${REPS:-5}" PREPARED="${PREPARED:-1}" CAP_MS="${CAP_MS:-150}"
if (( $# == 0 )); then set -- 10 128 512; fi
printf '%s\n' $'revision\tlang\tthreads\tn\tp\tweights\tmethod\tphase\tmedian_ms\tmax_asymmetry\tmax_scaled_error\traw_ms'
for t in ${THREADS:-1 4}; do
    export OPENBLAS_NUM_THREADS=$t OMP_NUM_THREADS=$t MKL_NUM_THREADS=$t BLIS_NUM_THREADS=$t
    for lang in ${LANGUAGES:-R python}; do
        case $lang in
            R) Rscript notes/architecture/weighted.R "$@" ;;
            python) "${PYTHON:-python/.venv/bin/python}" notes/architecture/weighted.py "$@" ;;
            *) echo "Unknown language $lang" >&2; exit 2 ;;
        esac
    done
done
