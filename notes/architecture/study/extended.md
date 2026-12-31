# Additional local R workloads

Run `extended.R THREADS [REPS [SEED [FAMILY]]]` from the worktree root.
Defaults are three timed batches per case, seed 73191 and all families.
Use the same seed and family in each paired process. Change `BUILD` to
the name given to `build.sh`. Change `BLOCK` for each independent run.

```sh
ulimit -c 0
set -eu
export BUILD=base BLOCK=1
export XTX_EXPECT="$PWD/.arch/study/$BUILD"
export R_LIBS="$XTX_EXPECT/lib"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
for t in 1 4; do
    OMP_NUM_THREADS="$t" Rscript --vanilla notes/architecture/study/extended.R "$t" 3 73191 all > "$XTX_EXPECT/extended-$BLOCK-$t.tsv"
done
```

The script sets `xtx.threads` explicitly. The loaded DLL must be under
`XTX_EXPECT` when set. Verify the DLL, BLAS and timer printed on stderr.
The thread count is the requested budget. Kernel scheduling and active
BLAS team sizes require separate instrumentation. Use `1 1 73191 groups`
for a short run of one family.

| Family | What varies | Work under study |
| --- | --- | --- |
| `selection` | 8,209 rows, 129 columns, signed weights. Each output has 1,024 entries. Numeric and indicator squares, disjoint, overlapping and repeated 16 by 64 selections, both strip orientations. | Compare public selection, including subsetting, with the entire weighted Gram and a gather. A full temporary holds 16,641 doubles. The public selection may itself choose the full product. |
| `quadratic` | 16,397 rows, factor slopes with 126 or 130 columns. Perturbing a four-valued slope makes every row distinct. | Compare building a fresh design plus its quadratic diagonal with reusing the same design. Both use the same symmetric matrix. Only repeated inputs can save row evaluations by deduplication. |
| `operator` | 12,289 rows, two crossed factors and a continuous term. One operator followed by 1, 5, 20 or 100 changing vectors. Five fresh weights with the same vector. | `rows` uses lazy row products. The other arm forces numerical setup via the diagonal, then reports `compact` or `setup_rows` according to the API. `build_setup` includes a fresh design. `setup` reuses its layout. Both timed action loops include constructing the operator. |
| `solve_fill` | 16,391 rows. Four response QR with regular, shifted and aliased predictors. | Compare complete solves with dense QR. Time normal equations on the regular design, column centering including means, dense and sparse construction, and predictions with 2 or 32 coefficient vectors. |
| `groups` | 32,771 rows, 97 groups, balanced or 29,891 observations in one group. | Measure coding, counts, means with raw and reused codes, sample variances and lookups. Two additional cases sum signed weights in ordered and shuffled rows of the same skewed groups. |

Family seeds add the one-based index in this table to the CLI seed. Inputs
are generated outside timing from base R. Use the same R version and
contrast settings for replay. These cases complement the common host grid.
They are diagnostics on one host and do not establish a portable crossover.

## Reading the TSV

Each case has an untimed correctness call and a pilot. The pilot targets
8 ms per batch, capped at 64 calls. Milliseconds are per complete call,
including any GC. One call for 100 operator actions includes all 100.
Use batch rows as observations. Compare build medians within seed, block,
threads, family, case, n and p. For the operator, compare the first measured
action count where setup pays for itself and check that longer loops agree.
The two quadratic widths have the same case names, so retain p.

Elapsed time uses `microbenchmark::get_nanotime` when installed and
`proc.time` otherwise. Process CPU sums user and system time across
threads. Coarse clocks can report zero for cheap batches. Linux
`peak_rss_kib` is cumulative process high-water RSS including prior
references. The largest single dense design is about 16.3 MiB. Allow
at least a few hundred MiB for the interpreter, BLAS, copies and scratch.

Base `model.matrix`, matrix products, QR and grouped dense residuals supply
references. The last result of every batch is checked outside timing,
including shapes and missing coefficient positions. Sparse results become
dense only during validation. Fills, codes and counts require exact values.
The maximum absolute error divided elementwise by `max(1, abs(reference))`
must be at most 1e-9, or 1e-7 for QR. Cancellation uses known integer
residuals after adding opposite powers of two. Error there is scaled by
the sum of absolute inputs with a 2e-13 diagnostic bound. Read `max_abs`
to see the largest loss in original units. A failed check stops the run.
