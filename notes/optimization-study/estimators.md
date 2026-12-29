# Estimator operations and execution plans

## Keep the estimation sample aligned

```r
m <- design_matrices(y ~ x, con, table = "d", weights = w,
                     include = ~ z + firm + worker)
g <- design_groups(m$x, m$include$worker)
h <- design_groups(m$x, m$include$firm)
design_statistic(g, "counts")
design_statistic(g, "nested", by = h)
design_statistic(g, "balanced", by = h)
```

The included names participate in missing-value handling without adding regressors. R returns aligned vectors for local data and column names for database designs. For local character identifiers, pass a factor to design_groups(). Python remote Formulaic designs accept `materializer_params={"include": ["w", "z", "firm", "worker"]}`. Including a weight column alone does not apply weights to products.

Counts follow group order. Nesting means each observed worker belongs to one firm. Balance checks equal counts within one grouping or equal positive counts across the full Cartesian product of two groupings. The scalar diagnostics run in SQL for remote groups.

## Center and scale

```r
D <- design_matrix(~ 0 + wt + hp, mtcars)
design_fuse({
    centered <- design_sweep(D, colMeans(D))
    scaled <- design_sweep(centered, c(1, 100), "/")
    crossprod(scaled)
})
```

Use one constant per expanded column in order, including the intercept if present. Both R and Python support subtraction, addition, multiplication and division. Local results are dense. Remote transformations feed the consuming query. A deferred statistic may require its own query.

## Inspect a weighted joint Gram matrix

```r
D <- design_matrix(~ x + v + z, con, table = "d")
X <- D[, c("(Intercept)", "x", "v"), drop = FALSE]
Z <- D[, c("(Intercept)", "x", "z"), drop = FALSE]
y <- with(D, y)
w <- with(D, w)
design_fuse({
    A <- cbind(X, Z, y)
    S <- crossprod(A, w * A)
    design_explain(S, analyze = TRUE)
})
```

```python
with XtX.design_fuse() as out:
    gram = d.T @ d
    plan = out.explain(gram, analyze=True)
    out.output(gram=gram)
```

Use `details = TRUE` in R or `details=True` in Python for a query-free preview. The preview covers supported operations with ready inputs. Pending work may need metadata or a local calculation such as solving for coefficients. Analysis executes the requested result and caches it in the block. The report covers newly executed statements. Inspect `statements` for SQL, source references, CTEs and measured host rows and bytes. References and CTEs are textual estimates. Physical scans and materialization depend on the engine. Host bytes measure result objects in memory and exclude wire overhead.

## Independent DuckDB measurements

| Workload | Before | After | What changed |
|---|---:|---:|---|
| [Weighted joint Gram](algebra/joint.R), 8M rows, 8 threads, five warm runs | 206 ms | 99 ms | Seven columns with five distinct expressions require 25 ordered products instead of 49 |
| [Balance](groups/diagnostics.R), 700k rows, 50k × 7 cells, four threads | 65 ms | 18 ms | One statement returns a scalar instead of fetching levels and 350k cells in three statements |
| [Repeated factor prediction](materialization/repeated.py), 1M rows, four threads, SQL replay | 38 ms | 27 ms | CTE reuse increased memory from 61 to 70 MB |

These measurements cover separate workloads. The weighted rewrite preserves the full output layout and operand order because extreme weights can make the two directions overflow differently.

## Where planning stops

Remote factor discovery and supported data-dependent transformations can wait until first use. Learning a transformation can still require reading a column. Arbitrary callbacks and some fitted specifications retain eager validation.

The planner uses known cardinalities to choose window plans for narrow designs with small groups on SQLite and PostgreSQL. Unknown counts keep the join without extra probes. An unindexed SQLite case with 100k rows and 50k groups fell from 181 to 143 ms. With a covering index the times were 106 and 107 ms.

The planner can inline expressions or share work through CTEs. In the [checkpoint study](materialization/README.md), temporary tables cut spill from 349 MB to about 13 MB under a 256 MB limit. Twelve sweeps required eleven statements instead of one. Timing varied from a modest gain to a 19% slowdown. Automatic temporary tables and a public design_cache() remain deferred. They would need lifecycle and transaction handling, and evidence that the savings justify additional round trips.

## End-to-end OLS

The [fresh-design comparison](ols/integrated.R) on 10 million DuckDB rows and eight threads took a median 44 ms for XtX and 39 ms for dbreg across nine randomized rounds after warmup. Coefficients and covariance matrices agreed within the script's tolerance of 1e-7. The ranges overlapped (39–47 ms and 36–46 ms). This run shows a small dbreg advantage for simple OLS. The joint Gram and balance improvements above target different workloads.
