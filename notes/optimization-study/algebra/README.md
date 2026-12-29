# Algebraic simplification of fused moments

From this directory, set R_LIBS to the installed scoped-graph R package and run
```
OPENBLAS_NUM_THREADS=1 Rscript probe.R 10000000
OPENBLAS_NUM_THREADS=1 Rscript edges.R
OPENBLAS_NUM_THREADS=1 Rscript weights.R 10000000
```

These DuckDB prototypes time SQL replay using DBI, eight threads, one warm-up and interleaved repetitions. The input design `~x+z` was already built. R setup, graph compilation, and linear algebra are outside the timing. The generated SQL is specific to the installed package at a39554c. Each trial uses the same table for all arms.

The exact six-expression block is in capture.R. The fused query is already one statement. Its 18 aggregate slots become 12 for this double-valued design with intercept and the same rows for every request. Reuse the response sum for the intercept response product and mean numerator. Reuse the row count for the default mean and the intercept Gram entry. A square of a double column can use multiplication and the same NULL and NaN indicators as the source. Reconstruct the response cross-products and scalar outputs with the original missing-data semantics as in edges.R. Do not generalize to na.rm=TRUE, volatile SQL, unknown data types or overflow-sensitive reassociation. A general implementation must handle empty sets too.

Median SQL milliseconds across seven randomized repetitions were 65 current, 51 replacing pow with multiplication, 42 additionally pruning redundant aggregates, 35 sharing the missingness checks, and 33 with all response checks omitted. The last comparison is an unsafe lower-bound experiment. This timing does not apply to code that already requests a single augmented Gram.

Weighted results use six alternating repetitions. Median times were 110 and 94 ms after pruning four slots, with all numerical guards retained. Keep the multiplication order of weighted products.
