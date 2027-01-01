# Matrix metadata and grouping measurements

From the repository root, compare archived main (`4f94fb5e`) with the starting
point (`3d540ce7`). Append the candidate's R library and Python study directory
to the respective commands. R needs microbenchmark and Matrix. Python needs
NumPy, pandas and Formulaic. Keep other heavy jobs off the machine.

The two launchers are no longer in the tree: `git checkout 38938e6f -- bench`
restores them.

```sh
ulimit -c 0
set -eu
mkdir -p .arch/metadata
export N=1000000 REPS=5 ROUNDS=2
for t in 1 4; do
    THREADS=$t Rscript bench/grouped.R .arch/study/main/lib .arch/study/meta0/lib \
        >".arch/metadata/R-$t.tsv"
    THREADS=$t python/.venv/bin/python bench/grouped.py .arch/study/main .arch/study/meta0 \
        >".arch/metadata/Python-$t.tsv"
done
```

[The R launcher](https://github.com/vincentarelbundock/XtX/blob/38938e6f/bench/grouped.R) and
[the Python launcher](https://github.com/vincentarelbundock/XtX/blob/38938e6f/bench/grouped.py) run each build in a fresh
process with matching XtX and BLAS limits. They reverse build order every
other round and read commits from each study's `rev` file. Omit the paths to
use the installed package and supply `XTX_REVISION`. Run prototypes separately
with `XTX_SERIES=prototype`. The default label is `production`.

Set `XTX_SECTION=groups` or `interaction` to restrict a run. TSV rows report
one round's median milliseconds after a warm-up and garbage collection.
Missing operations have no timing. `prepared_api=absent` identifies builds
without prepared measurements. R also writes the original minimum-time table
to stderr by default. Use `XTX_SECTION=legacy` for that table alone.

For composition or single-build runs, call [bench.R](bench.R) or
[bench.py](bench.py) directly with positional arguments for threads, rows and
repetitions. Set `XTX_REVISION` and matching OpenMP and BLAS thread limits
before launch. These workers accept `XTX_SECTION=composition` and default to
all three cases.

## Reading the operations

- **Groups** uses three numeric columns and ten rows per group. Sorted and
  shuffled keys cover doubles, integers, factors and strings. `code` calls
  `design_groups()` on a design and `code_matrix` starts from a matrix.
  `sum_raw` passes keys directly to `design_statistic()`. `sum_recode` builds
  groups inside the timed call. Both include coding. The one-thread target
  for shuffled doubles at one million rows is `sum_raw / sum_recode ≤ 1.5`.
  The coded statistics and broadcast reuse membership. The two indicator
  products transpose the grouping against either a design or its raw
  matrix. They use checked products in the candidate. Plain descriptive
  sums retain their existing order. Sums, means, both indicator products
  and scores have independent references.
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
