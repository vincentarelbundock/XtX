#!/usr/bin/env bash
# From the repository root, on the benchmark host. See README.md.
ulimit -c 0
set -euo pipefail
case ${1:-all} in
    all|tests|bench) mode=${1:-all} ;;
    *) echo "Usage: bash $0 [all|tests|bench]" >&2; exit 2 ;;
esac
unset LD_PRELOAD OPENBLAS_THREAD_TIMEOUT XTX_WRITE_FIXTURE XTX_HEAP XTX_HEAP_R PYTHONOPTIMIZE
export XTX_BENCH_CPUS=${XTX_BENCH_CPUS:-0,2,4,6}
export XTX_JEMALLOC=${XTX_JEMALLOC:-libjemalloc.so.2}
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE MALLOC_ARENA_MAX=2
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PATH="$PWD/python/.venv/bin:$PATH"
py=python/.venv/bin/python
src=notes/architecture
root=.arch/study
out=$root/closeout
test -x "$py"
test -f "$src/study/build.sh"
if [[ $mode != tests ]]; then
    taskset -c "$XTX_BENCH_CPUS" "$py" -S -c '
import os
if len(os.sched_getaffinity(0)) != 4:
    raise SystemExit("Set XTX_BENCH_CPUS to four available logical CPU IDs.")
'
    LD_PRELOAD="$XTX_JEMALLOC" "$py" -S -c 'import ctypes; ctypes.CDLL(None).mallctl'
fi
Rscript --vanilla -e 'options(xtx.threads=1L); for (p in c("microbenchmark", "Matrix", "DBI", "duckdb")) loadNamespace(p)'
"$py" -c 'import duckdb, formulaic, numpy, pandas, scipy'

# Use one archive per revision. Avoid mixing earlier runs into a new comparison.
builds=(ccaad2db:candidate)
if [[ $mode != tests ]]; then builds+=(4f94fb5e:main 694750c2:unify0 ce3f8e43:freezeA); fi
for pair in "${builds[@]}" closeout; do
    arm=${pair#*:}
    if [[ -e $root/$arm ]]; then
        echo "Use a fresh checkout. $root/$arm already exists." >&2
        exit 1
    fi
done
mkdir -p "$out"
for pair in "${builds[@]}"; do
    arm=${pair#*:}
    bash "$src/study/build.sh" "${pair%:*}" "$arm"
    printf '%s\t%s\n' "$arm" "$(cat "$root/$arm/rev")" >> "$out/revisions.tsv"
done
if [[ $mode != bench ]]; then bash "$src/verification/check.sh"; fi
if [[ $mode == tests ]]; then exit 0; fi
printf 'CPUs %s\n' "$XTX_BENCH_CPUS"
{
    printf 'CPUs %s\n' "$XTX_BENCH_CPUS"
    uname -smr
    LC_ALL=C lscpu | grep -E '^(Architecture|CPU\(s\)|Model name|Thread\(s\) per core):'
    cc --version | sed -n '1p'
    Rscript --vanilla -e 'options(xtx.threads=1L); cat(R.version.string, "\n", basename(sessionInfo()[["BLAS"]]), "\n")'
    "$py" -c 'import platform, numpy, scipy, pandas, formulaic
print("Python", platform.python_version())
for pkg in (numpy, scipy, pandas, formulaic):
    print(pkg.__name__, pkg.__version__)'
} > "$out/environment.txt"
"$py" "$src/verification/products.py" main freezeA candidate --reps 7 --rounds 2 > "$out/products.tsv"
taskset -c "$XTX_BENCH_CPUS" "$py" "$src/verification/selection.py" unify0 candidate > "$out/selection.tsv"
for t in 4 1; do
    XTX_PROFILE_THREADS=$t "$py" "$src/study/compare.py" candidate --rounds 2 --reps 4
    "$py" "$src/metadata/fits.py" candidate --threads "$t" --rounds 2 --reps 3
done
# Isolate XtX scaling from the small dense Newton solves.
"$py" "$src/metadata/fits.py" candidate --threads 4 --blas 1 --rounds 2 --reps 3
cp "$root"/factor-fits-candidate-t4-nboth-fboth-blas1{,.medians}.tsv "$out/"
cp "$root"/comparison-candidate{,-t1}{,.medians}.tsv "$out/"
cp "$root"/factor-fits-candidate-t{1,4}-nboth-fboth{,.medians}.tsv "$out/"
echo "Complete. Results are in $out."
