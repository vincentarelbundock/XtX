# Matrix metadata and grouping measurements

Use [bench.R](bench.R) and [bench.py](bench.py) from this revision for every
installation. Compare main `4f94fb5e`, the starting point `3d540ce7` and
the candidate. The harness uses the public API on each build. A missing
API leaves no row. R requires microbenchmark, and Python requires
NumPy, pandas and Formulaic in addition to XtX.

Run each build in isolation. Set `R_LIBS` and `PYTHON` to its installed
R library and Python interpreter, and `XTX_REVISION` to its commit ID.
Start at the repository root. Keep other heavy jobs off the machine.
Repeat in reverse order if differences are small.

```sh
ulimit -c 0
set -eu
export R_LIBS PYTHON XTX_REVISION
out=.arch/metadata
mkdir -p "$out"
src=notes/architecture/metadata
for t in 1 4; do
    export OMP_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t MKL_NUM_THREADS=$t BLIS_NUM_THREADS=$t
    export OMP_THREAD_LIMIT=$t OMP_DYNAMIC=FALSE
    Rscript --vanilla "$src/bench.R" "$t" 1000000 5 >"$out/$XTX_REVISION-R-$t.tsv"
    "$PYTHON" "$src/bench.py" "$t" 1000000 5 >"$out/$XTX_REVISION-Python-$t.tsv"
done
```

The arguments are threads, rows, and measured repetitions. Set
`XTX_SECTION` to `groups`, `interaction` or `composition` to restrict a
run. Each row reports median wall time after one untimed warm-up and a
collection. Both workers set and check XtX's thread option. The limits above
apply before BLAS loads. Check the actual library paths and BLAS build when
comparing installations.

## Cases

- **Interaction** uses up to 200,000 rows, 64 levels and signed weights.
  Compare `~ x * f`, `~ x + f + x:g`, sum contrasts and direct blocks.
  The input frame and block definitions already exist. `build_gram` includes
  construction. `gram` and `predict` reuse an existing design. `compile`
  reads an ordinary function, `bind` captures its design, and `bind_owned`
  starts from an explicit owner. `prepared_gram` reuses the resulting
  evaluator. The check compares the two ways of computing the product.
- **Composition** adds two numeric columns to the interaction. It uses
  at most 20,000 rows so a legacy dense copy stays manageable. Compare
  `stack`, `stack_predict` and prediction alone. The return type can differ
  across revisions. Check the dimensions in every worker.
- **Groups** uses three dense columns and ten observations per group,
  with the final group shorter when necessary. At one million rows there
  are 100,000 groups. Both workers use the same values and a stable
  permutation for the shuffled keys. Integer keys have gaps. Numeric
  doubles use fractional labels. Factors and padded strings represent the
  same groups. A character vector passed to the grouping constructor is
  wrapped in a named column so its values are treated as labels.
- **Coding cost** is included on both sides of `sum_raw / sum_recode`.
  Compare the shuffled numeric case at one thread with the proposed
  upper limit of 1.5. Also inspect integer keys. `sum_coded` and
  `wmean_coded` reuse membership. `code` builds the grouping from an
  existing design and `code_matrix` accepts a matrix directly. Grouped
  score bindings start from the same owned matrix. `bind_raw` supplies
  a key vector and `bind_coded` a grouping. `prepared_score` excludes
  setup. Checks outside timed regions compare sums, weighted means and
  scores with R's `rowsum` or NumPy indexed addition on binary fractions.

## Memory limits

For selected construction and binding rows, a separate invocation holds
one result live after garbage collection. `retained_bytes` is the change
in R's vector heap (eight bytes per Vcell), or Python's live allocations
traced since the call began (including NumPy buffers when tracked).
`NA` means unmeasured. Source data, previously allocated storage and
untracked native memory are excluded. Small values are sensitive to
allocator and runtime bookkeeping. Compare changes within each language.
Use a separate native profiler for peak memory, worker scratch and replay.
