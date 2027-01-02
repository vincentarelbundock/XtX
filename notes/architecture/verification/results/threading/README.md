# Weighted fits with separate XtX and BLAS limits

Local follow-up to the [validation run](../validation/README.md). Same
candidate (`ccaad2db`) and main (`4f94fb5e`), different host. The original
run did not time ordinary calls on main.

## Timing

Medians in milliseconds for 200,000 rows. Only the first timing column
excludes construction and setup. Compare the two ordinary totals for a
like-for-like change. The other pair compares the available fused APIs.
Thread counts are requested limits.

| Language | Factors | XtX | BLAS | Prepared solve | Main block total | Prepared total | Main ordinary total | Candidate ordinary total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Python | 1 | 1 | 1 | 47.4 | 49.8 | 52.3 | 28.1 | 59.0 |
| Python | 1 | 4 | 1 | 14.1 | 20.4 | 19.0 | 27.1 | 51.6 |
| Python | 1 | 4 | 4 | 50.9 | 41.6 | 56.5 | 29.1 | 64.1 |
| Python | 2 | 1 | 1 | 67.0 | 60.2 | 72.7 | 38.7 | 51.0 |
| Python | 2 | 4 | 1 | 20.5 | 22.0 | 26.4 | 31.5 | 32.7 |
| Python | 2 | 4 | 4 | 98.5 | 50.7 | 104.7 | 50.1 | 61.2 |
| R | 1 | 1 | 1 | 51.6 | 79.2 | 57.4 | 84.7 | 92.8 |
| R | 1 | 4 | 1 | 16.8 | 42.1 | 22.5 | 88.0 | 93.9 |
| R | 1 | 4 | 4 | 13.9 | 38.4 | 19.6 | 86.3 | 88.9 |
| R | 2 | 1 | 1 | 74.4 | 96.2 | 80.6 | 101.1 | 118.2 |
| R | 2 | 4 | 1 | 26.7 | 46.8 | 33.1 | 92.0 | 100.6 |
| R | 2 | 4 | 4 | 22.2 | 46.5 | 28.2 | 93.2 | 152.7 |

At a fixed one-thread BLAS limit, Python's prepared solve sped up
3.4× and 3.3× with four XtX threads. Main's block also benefited.
Prepared total time was close to main's block for one factor and
20% higher for two. Ordinary Python totals were 1.90× and 1.04×
main's ordinary totals at those limits. The one-factor loss persists
even with one XtX thread (2.10×). All 288 timed fits followed the
same path per fixture. Within each setting the largest coefficient
gap against the first Python block fit was below 8e-16 and the
reported losses agreed.

## Why the Python timings change

The Newton loop alternates XtX evaluations with NumPy linear solves
of order 101 or 130. On this machine, OpenBLAS workers continued using
CPU during subsequent XtX calls on the same four cores. The harness
had given both pools four threads. The binding did use four threads.

To isolate the effect, [the probe](probe.py) times ten identical
two-factor prepared evaluations before and after one NumPy solve.
It reads Linux per-thread CPU counters around the second batch.
In four fresh processes with four OpenBLAS threads, the batch went
from 13–15 ms to 76–140 ms. Three workers already present before
the first product each consumed 72–135 ms of CPU after the solve
returned. Three workers created at the first product each used about
13 ms. With one OpenBLAS thread, batch times changed by less than 1 ms within each process and
the extra CPU use disappeared.

This explains the local symptom. Repeat on the validation host before
revising its results, especially at five million rows. For this workload
try setting `OPENBLAS_NUM_THREADS=1` before Python starts and
`XtX.options(threads=4)` in Python. Larger dense solves may benefit
from a different balance. The package leaves global BLAS settings alone.

## Reproduction

AMD Ryzen AI 7 PRO 450, Linux, CPUs 0, 2, 4, 6. Python 3.15.3, NumPy
2.6.0 with OpenBLAS, SciPy 1.18.1, pandas 3.1.2, formulaic 1.2.2,
R 4.5.3 with libblas.so.3. No NumExpr installed. Each worker warmed
up once before three timed fits. The second round reversed build and
mode order. The three settings ran sequentially on a shared laptop.
Treat small differences cautiously.

From the repository root with the [verification dependencies](../../README.md)
and fresh study directories, run

```bash
unset OPENBLAS_THREAD_TIMEOUT
bash notes/architecture/study/build.sh 4f94fb5e main
bash notes/architecture/study/build.sh ccaad2db candidate
for pair in 41 44 11; do
    python/.venv/bin/python notes/architecture/metadata/fits.py candidate \
        --threads "${pair:0:1}" --blas "${pair:1:1}" --rows 200000 --rounds 2 --reps 3
done
```

The TSV files here contain the raw runs and medians. The full
[comparison script](../../compare.sh) also covers five million rows.

For the Linux probe with this NumPy wheel, run in a fresh shell
after building the candidate.

```bash
unset OPENBLAS_THREAD_TIMEOUT
export PYTHONPATH="$PWD/.arch/study/candidate/src/python/src"
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
export MALLOC_ARENA_MAX=2 OMP_THREAD_LIMIT=4
for b in 4 1 1 4; do
    OPENBLAS_DEFAULT_NUM_THREADS=$b taskset -c 0,2,4,6 python/.venv/bin/python \
        notes/architecture/verification/results/threading/probe.py \
        --method prepared --threads 4 --blas "$b" --n 200000 --factors 2
done
```

See [ordinary fit and product profiles](costs.md) for the remaining costs.
