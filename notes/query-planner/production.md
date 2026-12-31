# Multi-output numeric panels in the in-memory planner

The [shared C planner](../../c/src/plan.c) now emits a panel step for compatible consumers in the current stage of a graph. The [executor](../../c/src/tiles.c) builds each block of numeric columns once, optionally computes one prediction and runs the existing expression bytecode. Each consumer identifies its expression and final destination. The same graph can return a prediction, use it in multiple residual calculations and accumulate column summaries.

For example, in [the regression example](design.md), R prepares the design once per step, including any integer conversions. Each worker packs a row block once and computes fitted values once. The fitted values go to their final result. The residual score, squared error and weighted diagonal read the same block and keep partial sums. No full-length residual or squared residual is required. Dense matrices still undergo a range check before the computation. A shared pass can read packed values multiple times.

## Boundaries

* R and Python use the same plan format and C executor. The existing tiled row expressions label in an analyzed explanation reports successful execution. A preview reports eligibility only.
* Eligible designs are dense column-major matrices and supported numeric formulas, including numeric interactions. Python retains its existing requirement of a Fortran-contiguous dense design for tiled execution. Column totals, unweighted or weighted Gram diagonals, single-column response products, a shared prediction and related double sums can participate.
* The planner requires at least two design reads to share. It respects the existing expression limit and reduction memory budget. There is no new fitted cutoff for height, width or worker count.
* Full Gram pairs, quadratic forms, factor designs and grouped operations keep their existing kernels. Independent coefficients, multi-column right-hand sides or a requested intermediate that cannot be emitted can prevent grouping. The planner can leave the entire group on the previous path. SQL is unchanged.
* Unexpected ranges and nonfinite inputs can trigger a retry. A failed pass publishes no outputs. Reordering reductions can change floating-point rounding.

## Measurement

The [driver](production.R) times whole R calls to design_fuse with default deduplication. The baseline is bcdb4323. Each cell is the median of seven warmed calls on one Linux machine. Heights are 1,003 and 100,003. The generator uses 4 or 32 variables plus an intercept for formula designs, giving 5 or 33 columns for all three representations. The four workloads cover a fitted regression score and loss with a weighted diagonal, two response products, column sums with sums of squares, and two response products with column sums and a weighted diagonal.

The serial comparison caps OpenMP at one. The parallel comparison requests four XtX workers with an OpenMP maximum of four. Small workloads can use fewer. Both set OPENBLAS_NUM_THREADS=1. OpenMP BLAS may still thread in the parallel run. Results measure elapsed time, including host costs and any garbage collection. The runs used separate processes. They do not establish portable crossover points or Python timings.

From this directory, set BASE and PANEL to the installation library directories, each containing XtX, then run the following commands.

```sh
export OPENBLAS_NUM_THREADS=1
for t in 1 4; do
    OMP_NUM_THREADS=$t R_LIBS="$BASE" Rscript production.R "/tmp/base-$t.csv"
    OMP_NUM_THREADS=$t R_LIBS="$PANEL" Rscript production.R "/tmp/panel-$t.csv"
done
Rscript production-compare.R /tmp/base-1.csv /tmp/panel-1.csv /tmp/base-4.csv /tmp/panel-4.csv
```

## Results

Across [96 comparisons](production.csv), 95 had a lower median elapsed time with the new planner. The median ratio of new to baseline elapsed time was 0.601. This grid deliberately targets eligible combinations. It cannot estimate a speedup for all XtX workloads.

| Workload at 100,003 rows | Lower elapsed time | Median time reduction |
|---|---:|---:|
| Fitted values, score, squared error and weighted diagonal | 12/12 | 61% |
| Two response products | 12/12 | 31% |
| Column sums and sums of squares | 12/12 | 49% |
| Mixed summaries | 11/12 | 68% |
| All large cases | 47/48 | 47% |

The large serial cases had a median time reduction of 52%. The four-worker cases had a median reduction of 42%. An early scalar sum loop slowed some continuous designs. Reusing the existing four-accumulator block dot product removed that regression in this sweep.

The slower case was the four-worker mixed summary with 33 continuous formula columns. It took 3.068 ms versus 2.876 ms. Five further batches on a fresh design of the same shape, running the panel build first, yielded 1.922, 1.983, 2.070, 1.939 and 1.911 ms versus 2.852, 3.007, 2.974, 3.775 and 2.998 ms. These are seven-call medians with new responses per batch. The original observation remains in the table. Timing variability and occasional very expensive baseline calls on wide integer designs make the median across cases more informative here than a sum of timings.

## Backward demand and forward fusion

The recorder preserves an unadorned main-diagonal extraction as a graph operation. The C scheduler walks backward from requested outputs and tracks which producers have a consumer needing a full result. Given a plain local design, it can redirect the diagonal reader to the operands of an unweighted Gram, a weighted Gram, or a self cross-product. The original graph remains intact. A subsequent request can still compute the full Gram. An already computed Gram, an explicitly requested Gram or a live consumer such as a solve keeps the full path.

The projected result can use the standalone Gram diagonal kernel, share the numeric panel with other reductions, or reuse an equivalent diagonal. This also works with factor designs through the standalone kernel. R's ordinary diag() call and NumPy's np.diag() and np.diagonal() calls with one argument are covered for supported products. Offsets, custom axes, arbitrary matrix slices, general quadratic rewrites and compressed graphs are outside this rule. The new reduction can change rounding.

### Isolating the effects

The [diagonal driver](diagonal.R) checks each result against the full matrix version. All columns in the [timings](diagonal.csv) include a weighted Gram diagonal, a response product and column sums on 20,003 dense rows. The table reports median milliseconds over seven calls. Full forces the Gram with design_compute. Reduced permits the rewrite but disables graph tiles, which includes the cost of a declined panel and replanning. Fused enables both optimizations. Explicit spells the request as gram_diagonal with tiles enabled. The full and reduced columns are controls within the current build.

| Workers requested | Columns | Full | Reduced | Fused | Explicit |
|---:|---:|---:|---:|---:|---:|
| 1 | 8 | 1.53 | 1.82 | 0.75 | 0.62 |
| 1 | 64 | 10.99 | 9.27 | 2.24 | 2.04 |
| 1 | 256 | 70.54 | 36.67 | 7.47 | 7.26 |
| 4 | 8 | 1.72 | 1.97 | 0.72 | 0.56 |
| 4 | 64 | 9.70 | 9.12 | 1.52 | 1.29 |
| 4 | 256 | 40.30 | 36.05 | 4.53 | 3.86 |

Projection alone lost time at eight columns. The combined plan was faster than the forced full path for all six cases. Explicit requests remained slightly faster. Run the following from this directory with the package installed.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript diagonal.R /tmp/diagonal-1.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 Rscript diagonal.R /tmp/diagonal-4.csv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 Rscript diagonal-memory.R
```

On a separate 21,000-row factor design with 3,000 columns, the [memory check](diagonal-memory.R) measured a largest individual R allocation of 72,000,048 bytes when forcing the Gram and 24,056 bytes with projection. Rprofmem records individual R allocations. This comparison does not measure peak process memory or all native scratch.
