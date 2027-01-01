# Matrix metadata and grouping measurements

Use [the study builder](../study/build.sh) for each revision in separate
archives. The measurements compare main (`4f94fb5e`), the metadata
starting point (`3d540ce7`) and the candidate (`6119ca2d`). Run
[bench.R](bench.R) and [bench.py](bench.py) in fresh processes on an
otherwise idle machine. The example uses the same CPU affinity as this
study. Adapt the CPU list to the machine. The R packages include
microbenchmark and Matrix. Python needs NumPy, pandas and Formulaic.

```sh
ulimit -c 0
set -eu
here=notes/architecture/metadata
for pair in 4f94fb5e:main 3d540ce7:meta0 6119ca2d:designH; do
    bash notes/architecture/study/build.sh "${pair%:*}" "${pair#*:}"
done
mkdir -p .arch/metadata
export XTX_SECTION=all OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE
export OPENBLAS_THREAD_TIMEOUT=1 MALLOC_ARENA_MAX=2
for round in 1 2; do
    builds="main meta0 designH"
    if [ "$round" = 2 ]; then builds="designH meta0 main"; fi
    for t in 1 4; do
        export XTX_THREADS=$t OMP_NUM_THREADS=$t OMP_THREAD_LIMIT=$t
        export OPENBLAS_NUM_THREADS=$t OPENBLAS_DEFAULT_NUM_THREADS=$t
        export MKL_NUM_THREADS=$t BLIS_NUM_THREADS=$t NUMEXPR_NUM_THREADS=$t
        for arm in $builds; do
            export XTX_EXPECT="$PWD/.arch/study/$arm"
            export XTX_REVISION=$(cut -c1-8 "$XTX_EXPECT/rev")
            export R_LIBS="$XTX_EXPECT/lib" PYTHONPATH="$XTX_EXPECT/src/python/src"
            prefix=".arch/metadata/production-$round-$arm-$t"
            taskset -c 0,2,4,6 Rscript --vanilla "$here/bench.R" "$t" 1000000 5 >"$prefix-R.tsv"
            taskset -c 0,2,4,6 python/.venv/bin/python "$here/bench.py" "$t" 1000000 5 >"$prefix-py.tsv"
        done
    done
done
```

Skip the build loop when reusing these archives. To restrict the run,
set `XTX_SECTION` to `groups`, `interaction` or `composition`. Each TSV
row records the median of five calls after warmup and garbage collection.
Missing operations have no timing. A second round reverses build order.

### Repeat the current comparison

The [checked grouped sums](CHECKED.md) use the same script. Build
`4f94fb5e:main` and `b70041bd:designP` in the first loop. Set
`XTX_SECTION=groups`. In the measurement loop use `builds="main designP"`
in round one and `builds="designP main"` in round two. The [worker
comparison](SCHEDULE.md) uses continuous random inputs and different
revisions to separate the cost of checking sums from the schedule.

## Reading the operations

- **Groups** uses three numeric columns and ten rows per group. Sorted and
  shuffled keys cover doubles, integers, factors and strings. `code` calls
  `design_groups()` on a design and `code_matrix` starts from a matrix.
  `sum_raw` passes keys directly to `design_statistic()`. `sum_recode` builds
  groups inside the timed call. Both include coding. The one-thread target
  for shuffled doubles at one million rows is `sum_raw / sum_recode ≤ 1.5`.
  The coded statistics and broadcast reuse membership. The two indicator
  products transpose the grouping against either a design or its raw
  matrix. At `6119ca2d` only the indicator product used checked sums.
  The revised contract extends checked sums to descriptive statistics.
  Sums, means, both indicator products and scores have independent references.
- **Interaction** compares `~ x * f`, `~ x + f + x:g`, sum contrasts and
  direct blocks at up to 200,000 rows and 64 levels. `build_gram` includes
  construction. `gram` applies signed weights to an existing design.
- **Preparation** separates `design_compile()` (`compile`) and `design_own()`
  (`own`) from binding. Compare `bind` with `bind_owned` for interactions and
  `bind_raw` with `bind_coded` for grouped keys on the same owned matrix.
  `prepared_gram` and `prepared_score` reuse the bound evaluator.
- **Composition** adds two numeric columns to an interaction at up to 20,000
  rows. Compare `stack`, `stack_predict` and prediction alone.

## Retained memory

A separate call measures bytes released when dropping one result. Shared
inputs, parents and caches stay live. R counts nodes and vector cells,
collecting twice per reading so weak references can release their buffers.
Python uses `tracemalloc`, including NumPy buffers when tracked. Compare
`retained_bytes` within each language. Small deltas can reflect runtime
bookkeeping and are reported unchanged. `NA` means unmeasured. Use a native
profiler for peak memory, temporary workspace and untracked allocations.

## Wide matrices

Run [width.R](width.R) and [width.py](width.py) in each study installation.
The arguments are thread count and repetitions. For example, for a study
directory named candidate, run the following at the repository root.

```sh
ulimit -c 0
set -eu
export XTX_EXPECT="$PWD/.arch/study/candidate"
export R_LIBS="$XTX_EXPECT/lib" PYTHONPATH="$XTX_EXPECT/src/python/src"
export OPENBLAS_THREAD_TIMEOUT=1 OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE
for t in 1 4
do
    export OPENBLAS_NUM_THREADS=$t MKL_NUM_THREADS=$t OMP_NUM_THREADS=$t OMP_THREAD_LIMIT=$t
    taskset -c 0,2,4,6 Rscript --vanilla notes/architecture/metadata/width.R "$t" 7
    taskset -c 0,2,4,6 python/.venv/bin/python notes/architecture/metadata/width.py "$t" 7
done
```

The input has 20,000 rows and 512 columns. Each call uses the full design
with eight responses, or selects six columns with one repeated position
and computes a weighted Gram, eight scores per column or a prediction.
The design is ready before timing. Selections happen inside the timed calls.
All numbers are small binary fractions and the dense answers are exact.
The process high-water mark includes data creation, validation and previous
operations. Compare it only within languages.
