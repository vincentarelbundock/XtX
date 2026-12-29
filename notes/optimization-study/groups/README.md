# Reusing groups in estimation

Create a grouping once for each fixed effect. Reuse the same objects for diagnostics and transformations. Rebuild them and the design if the source data change.

```r
X <- design_matrix(~ 0 + x + y, con, table = "panel")
g <- design_groups(X, "worker")
h <- design_groups(X, "firm")
design_statistic(X, "varying", by = g)
design_statistic(g, "singletons")
design_statistic(g, "occupied", by = h)
design_statistic(g, "components", by = h)
```

The last two calls count observed worker–firm pairs and connected components of the bipartite graph. A worker who changes firms connects those firms. Only observed levels count. Remote groupings cache scalar summaries, including minimum and maximum occupied cell sizes (`min_size` and `max_size`). Components may need one row of compact identifiers per occupied pair when the cached summaries cannot determine the answer.

The variation test gives one flag per column. One group with a known difference suffices for a positive answer. Without such a group, a missing value makes the answer unknown. A positive flag does not guarantee positive standard deviations in every group. Before dividing, check for singleton groups and zero scales. In particular, omit the intercept.

```r
design_fuse({
    M <- design_statistic(X, "mean", by = g)
    S <- design_statistic(X, "sd", by = g)
    W <- (X - g %*% M) / (g %*% S)
    crossprod(W)
})
```

```python
with XtX.design_fuse() as out:
    M = XtX.design_statistic(X, "mean", by=g)
    S = XtX.design_statistic(X, "sd", by=g)
    W = (X - g @ M) / (g @ S)
    out.output(gram=W.T @ W)
```

For matching unweighted reductions, the SQL can compute both sets of statistics with a shared grouped subquery and join. Centered variance uses a window, so a single statement can still require multiple passes. The sample denominator is the number of observations minus one. For var and sd, nonnegative integer weights represent repeated observations. Zero frequencies omit rows. The new min, max, nobs and varying reductions are unweighted.

The remote graph tracks constancy through grouping lookups and supported scalar and column arithmetic. When testing the result against the same grouping it can skip the second grouping step while preserving missing-value checks. It does not infer that a numerically estimated mean equals every original observation, remove columns from the supplied design or persist data-derived variation flags across calls.

## Measurements

Both scripts use an installed build of XtX and check the answers before reporting timings. Run them with Rscript from the repository root.

| [DuckDB](transform.R), one million rows, 50,000 groups | Independent grouping objects | Same grouping object |
|---|---:|---:|
| Gram of two standardized columns | 297 ms | 223 ms |
| Variation of scaled group means | 118 ms | 69 ms |

These are medians over five randomized warm rounds in R with four DuckDB threads. Both objects use the same database column. The independent objects prevent the planner from relying on identity. Timings varied substantially. A separate Python run with 100,000 groups went from 353 to 290 ms with one thread and from 294 to 319 ms with four threads under load. A smaller SQL plan does not guarantee a faster fit.

| [Local R](local.R), 300,000 rows, 30,000 groups | Split and apply | XtX |
|---|---:|---:|
| Variation | 66 ms | 2.6 ms |
| Sample variance | 298 ms | 14.8 ms |
| Frequency-weighted sample standard deviation | 362 ms | 25.8 ms |

Local results compare a reference implementation with the new native kernel through the public API. They are medians of three runs, with five calls per XtX run. Neither benchmark measures a complete dbreg estimator.
