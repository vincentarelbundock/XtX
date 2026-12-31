#!/usr/bin/env bash
# From the worktree root after installing both packages:
#   bash notes/architecture/bench.sh --smoke
#   THREADS=4 LANGUAGES=R bash notes/architecture/bench.sh f fg
#   METHODS='dispatch block prepared native' bash notes/architecture/bench.sh small
#   SKIP_SLOW=1 bash notes/architecture/bench.sh > measurements.tsv
# One process per language, thread budget and case. To isolate a peak RSS:
#   METHODS=prepared OUTPUTS=gradient bash notes/architecture/bench.sh 128
# SKIP_SLOW omits Python's dense full dispatch only. REPS overrides repeats.
ulimit -c 0
set -euo pipefail
ulimit -v 33554432
export MALLOC_ARENA_MAX=2 R_LIBS="$PWD/.arch/lib"
export REVISION="$(git rev-parse --short=12 HEAD)" SMOKE=0
export METHODS="${METHODS:-dispatch block prepared}" OUTPUTS="${OUTPUTS:-gradient full}"
# "native" uses a hand-written R callback and the prebound Python interpreter.
if [[ " $METHODS " == *" native "* && " ${LANGUAGES:-R python} " == *" R "* ]]; then
    if [[ ! -f .arch/native.so || notes/architecture/native.c -nt .arch/native.so ||
          .arch/lib/XtX/include/xtx_tiles.h -nt .arch/native.so ]]; then
        cp notes/architecture/native.c .arch/native.c
        (cd .arch && PKG_CPPFLAGS=-I./lib/XtX/include R CMD SHLIB --preclean native.c) >&2
    fi
fi
default=(small f fg f5 fg5 10 128 512)
if [[ ${1:-} == --smoke ]]; then
    shift
    export SMOKE=1
    THREADS=${THREADS:-1}
    default=(small fg 128)
fi
if (( $# == 0 )); then set -- "${default[@]}"; fi
printf '%s\n' $'revision\tlang\tversions\tthreads\tcase\tn\tp\tmethod\toutputs\tconstruct_ms\tprepare_ms\tfirst_ms\tmedian_ms\tmin_ms\tmax_ms\tprocess_peak_MiB\tgradient_ss\thessian_ss\tmax_scaled_error\traw_ms'
for t in ${THREADS:-1 4}; do
    export OPENBLAS_NUM_THREADS=$t OMP_NUM_THREADS=$t MKL_NUM_THREADS=$t BLIS_NUM_THREADS=$t
    for tag in "$@"; do
        case $tag in
            small) n=100 ;;
            f|fg) n=200000 ;;
            f5|fg5) n=5000000 ;;
            10) n=2000000 ;;
            128) n=20000 ;;
            512) n=4000 ;;
            *) echo "Unknown case $tag" >&2; exit 2 ;;
        esac
        reps=17
        if [[ $tag == small || $tag == f || $tag == fg ]]; then reps=61; fi
        if (( SMOKE )); then
            reps=3
            if (( n > 512 )); then n=512; fi
            tag="smoke-$tag"
        fi
        for lang in ${LANGUAGES:-R python}; do
            case $lang in
                R) Rscript notes/architecture/bench.R "$tag" "$n" "${REPS:-$reps}" ;;
                python)
                    python/.venv/bin/python notes/architecture/bench.py "$tag" "$n" "${REPS:-$reps}" ;;
                *) echo "Unknown language $lang" >&2; exit 2 ;;
            esac
        done
    done
done
